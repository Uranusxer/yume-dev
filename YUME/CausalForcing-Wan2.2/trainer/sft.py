"""
Stage 0: SFT Trainer with per-frame action conditioning.
Follows the same pattern as trainer/diffusion.py but simplified for SFT:
- No real_score / fake_score
- I2V / T2V alternating training
- Per-frame action indices from dataset
"""
import gc
import logging
import os
import time

import torch
import torch.distributed as dist
import wandb
from omegaconf import OmegaConf

from model.sft import SFTModel22
from utils.dataset import cycle
from utils.misc import set_seed
from utils.distributed import (
    EMA_FSDP,
    barrier,
    fsdp_wrap,
    fsdp_state_dict,
    launch_distributed_job,
)


class SFTTrainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        # ----- 1. Distributed setup -----
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()

        self.dtype = (
            torch.bfloat16 if config.mixed_precision else torch.float32
        )
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.disable_wandb = getattr(config, "disable_wandb", True)

        # Random seed
        if getattr(config, "seed", 0) == 0:
            random_seed = torch.randint(
                0, 10000000, (1,), device=self.device
            )
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()
        set_seed(config.seed + global_rank)

        # Wandb
        if self.is_main_process and not self.disable_wandb:
            wandb.login(
                host=getattr(config, "wandb_host", None),
                key=getattr(config, "wandb_key", None),
            )
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=getattr(config, "config_name", "sft"),
                mode="online",
                entity=getattr(config, "wandb_entity", None),
                project=getattr(config, "wandb_project", "sft"),
                dir=getattr(config, "wandb_save_dir", None),
            )

        self.output_path = getattr(config, "logdir", "logs/sft")

        # ----- 2. Model -----
        self.model = SFTModel22(config, device=self.device)

        # FSDP wrap generator
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=getattr(
                config, "sharding_strategy", "hybrid_full"
            ),
            mixed_precision=config.mixed_precision,
            wrap_strategy=getattr(
                config, "generator_fsdp_wrap_strategy", "size"
            ),
        )

        # FSDP wrap text encoder (frozen)
        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=getattr(
                config, "sharding_strategy", "hybrid_full"
            ),
            mixed_precision=config.mixed_precision,
            wrap_strategy=getattr(
                config, "text_encoder_fsdp_wrap_strategy", "size"
            ),
        )

        # VAE to device (only if loading raw video)
        if self.model.vae is not None:
            self.model.vae = self.model.vae.to(
                device=self.device, dtype=self.dtype
            )

        # ----- 3. Optimizer -----
        self.generator_optimizer = torch.optim.AdamW(
            [
                p
                for p in self.model.generator.parameters()
                if p.requires_grad
            ],
            lr=config.lr,
            betas=(
                getattr(config, "beta1", 0.9),
                getattr(config, "beta2", 0.999),
            ),
            weight_decay=getattr(config, "weight_decay", 0.01),
        )

        # ----- 4. Dataset & Dataloader -----
        from utils.sft_dataset import SFTDataset

        dataset = SFTDataset(
            manifest_path=config.data_manifest,
            max_frames=getattr(config, "num_frames", 31),
        )
        self.dataset = dataset
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True
        )
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=getattr(config, "batch_size", 1),
            sampler=sampler,
            num_workers=getattr(config, "num_workers", 4),
            pin_memory=True,
        )
        if self.is_main_process:
            print(f"SFT Dataset size: {len(dataset)}")
        self.dataloader = cycle(dataloader)

        # ----- 5. EMA (optional) -----
        ema_weight = getattr(config, "ema_weight", 0)
        self.generator_ema = None
        if ema_weight and ema_weight > 0:
            ema_start = getattr(config, "ema_start_step", 0)
            if self.step >= ema_start:
                self.generator_ema = EMA_FSDP(
                    self.model.generator, decay=ema_weight
                )

        # ----- 6. Resume from checkpoint -----
        if getattr(config, "generator_ckpt", None):
            self._load_checkpoint(config.generator_ckpt)

        # ----- 7. Misc -----
        self.max_grad_norm = getattr(config, "max_grad_norm", 10.0)
        self.previous_time = None

    def _load_checkpoint(self, ckpt_path):
        if self.is_main_process:
            print(f"Loading generator from {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location="cpu")
        if "generator" in state_dict:
            state_dict = state_dict["generator"]
            fixed = {}
            for k, v in state_dict.items():
                if k.startswith("model._fsdp_wrapped_module."):
                    k = k.replace(
                        "model._fsdp_wrapped_module.", "model.", 1
                    )
                fixed[k] = v
            state_dict = fixed
        elif "model" in state_dict:
            state_dict = state_dict["model"]
        self.model.generator.load_state_dict(state_dict, strict=False)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    def save(self):
        if self.is_main_process:
            print("Gathering distributed model states...")
        generator_sd = fsdp_state_dict(self.model.generator)

        save_dict = {"generator": generator_sd}
        if self.generator_ema is not None:
            save_dict["generator_ema"] = self.generator_ema.state_dict()

        if self.is_main_process:
            ckpt_dir = os.path.join(
                self.output_path, f"checkpoint_model_{self.step:06d}"
            )
            os.makedirs(ckpt_dir, exist_ok=True)
            path = os.path.join(ckpt_dir, "model.pt")
            torch.save(save_dict, path)
            print(f"Saved to {path}")

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------
    def train_one_step(self, batch):
        if self.step % 20 == 0:
            torch.cuda.empty_cache()

        # --- Data ---
        text_prompts = batch["prompts"]
        clean_latent = batch["clean_latent"].to(
            device=self.device, dtype=self.dtype
        )
        action_indices = batch["action_indices"].to(
            device=self.device, dtype=torch.long
        )

        # --- I2V / T2V alternation (even=I2V, odd=T2V) ---
        is_i2v = self.step % 2 == 0

        # --- Encode text ---
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(
                text_prompts=text_prompts
            )
        prompt_embeds = conditional_dict["prompt_embeds"]  # (B, 512, 4096)

        # --- Loss ---
        loss, log_dict = self.model.generator_loss(
            clean_latent=clean_latent,
            prompt_embeds=prompt_embeds,
            action_indices=action_indices,
            is_i2v=is_i2v,
        )

        # --- Backward + step ---
        self.generator_optimizer.zero_grad()
        loss.backward()
        grad_norm = self.model.generator.clip_grad_norm_(self.max_grad_norm)
        self.generator_optimizer.step()

        self.step += 1

        # --- EMA ---
        ema_start = getattr(self.config, "ema_start_step", 0)
        if (
            self.generator_ema is None
            and getattr(self.config, "ema_weight", 0) > 0
            and self.step >= ema_start
        ):
            self.generator_ema = EMA_FSDP(
                self.model.generator,
                decay=self.config.ema_weight,
            )
        if self.generator_ema is not None and self.step >= ema_start:
            self.generator_ema.update(self.model.generator)

        # --- Logging ---
        if self.is_main_process:
            log_dict_scalar = {
                "sft/loss": loss.item(),
                "sft/grad_norm": grad_norm.item(),
                "sft/is_i2v": float(is_i2v),
            }
            if not self.disable_wandb:
                wandb.log(log_dict_scalar, step=self.step)
            if self.step % 10 == 0:
                mode = "I2V" if is_i2v else "T2V"
                print(
                    f"[Step {self.step}] {mode}  loss={loss.item():.4f}  "
                    f"grad_norm={grad_norm.item():.2f}"
                )

        # --- GC ---
        gc_interval = getattr(self.config, "gc_interval", 100)
        if self.step % gc_interval == 0:
            if self.is_main_process:
                logging.info("Running GC.")
            gc.collect()

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------
    def train(self):
        max_steps = getattr(self.config, "max_steps", 100000)
        log_iters = getattr(self.config, "log_iters", 500)

        while self.step < max_steps:
            batch = next(self.dataloader)
            self.train_one_step(batch)

            # Save checkpoint
            no_save = getattr(self.config, "no_save", False)
            if (not no_save) and self.step % log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            barrier()

            if self.is_main_process:
                current_time = time.time()
                if self.previous_time is not None:
                    if not self.disable_wandb:
                        wandb.log(
                            {
                                "sft/iter_time": current_time
                                - self.previous_time
                            },
                            step=self.step,
                        )
                self.previous_time = current_time

        if self.is_main_process:
            print(f"Training finished at step {self.step}")

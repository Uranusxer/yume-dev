"""
Wan2.2 5B TI2V — Stage 2a: ODE Regression.
Mirrors model/ode_regression.py but uses Wan2.2 wrappers.
"""
import torch.nn.functional as F
from typing import Tuple
import torch

from model.base_wan2_2 import BaseModel22
from utils.wan2_2_wrapper import Wan22DiffusionWrapper, Wan22TextEncoder, Wan22VAEWrapper


class ODERegression22(BaseModel22):
    def __init__(self, args, device):
        super().__init__(args, device)
        self.generator = Wan22DiffusionWrapper(**getattr(args, "model_kwargs", {}), is_causal=True)
        self.generator.model.requires_grad_(True)
        if getattr(args, "generator_ckpt", False):
            print(f"Loading pretrained generator from {args.generator_ckpt}")
            state_dict = torch.load(args.generator_ckpt, map_location="cpu")['generator']
            self.generator.load_state_dict(state_dict, strict=True)

        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True
        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()

        self.timestep_shift = getattr(args, "timestep_shift", 1.0)

    def _initialize_models(self, args, device):
        checkpoint_path = getattr(args, "model_kwargs", {}).get(
            "model_name", "/cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B")

        self.generator = Wan22DiffusionWrapper(**getattr(args, "model_kwargs", {}), is_causal=True)
        self.generator.model.requires_grad_(True)

        self.text_encoder = Wan22TextEncoder(checkpoint_path=checkpoint_path)
        self.text_encoder.requires_grad_(False)

        self.vae = Wan22VAEWrapper(checkpoint_path=checkpoint_path)
        self.vae.requires_grad_(False)

        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    @torch.no_grad()
    def _prepare_generator_input(self, ode_latent: torch.Tensor, tf=False, causal=True) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_denoising_steps, num_frames, num_channels, height, width = ode_latent.shape

        uniform_timestep = True
        index = self._get_timestep(
            0,
            len(self.denoising_step_list),
            batch_size,
            num_frames,
            self.num_frame_per_block,
            uniform_timestep=uniform_timestep
        )

        if getattr(self.args, 'i2v', False):
            index[:, 0] = len(self.denoising_step_list) - 1

        noisy_input = torch.gather(
            ode_latent, dim=1,
            index=index.reshape(batch_size, 1, num_frames, 1, 1, 1).expand(
                -1, -1, -1, num_channels, height, width).to(self.device)
        ).squeeze(1)

        timestep = self.denoising_step_list[index].to(self.device)
        return noisy_input, timestep

    def generator_loss(self, ode_latent: torch.Tensor, conditional_dict: dict) -> Tuple[torch.Tensor, dict]:
        clean_latent = ode_latent[:, -1]
        target_latent = ode_latent[:, -2]
        ode_latent_valid = ode_latent[:, :-1]

        noisy_input, timestep = self._prepare_generator_input(
            ode_latent=ode_latent_valid, tf=True, causal=True)

        _, pred_image_or_video = self.generator(
            noisy_image_or_video=noisy_input,
            conditional_dict=conditional_dict,
            timestep=timestep,
            clean_x=clean_latent
        )

        mask = timestep != 0
        loss = F.mse_loss(pred_image_or_video[mask], target_latent[mask], reduction="mean")

        log_dict = {
            "unnormalized_loss": F.mse_loss(pred_image_or_video, target_latent, reduction='none').mean(dim=[1, 2, 3, 4]).detach(),
            "timestep": timestep.float().mean(dim=1).detach(),
            "input": noisy_input.detach(),
            "output": pred_image_or_video.detach(),
        }
        return loss, log_dict

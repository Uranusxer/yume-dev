"""
Wan2.2 5B TI2V wrappers for Causal Forcing.
Mirrors the interface of utils/wan_wrapper.py for Wan2.1.
"""
import types
import sys
import os
from typing import List, Optional

import torch
from torch import nn

from utils.scheduler import SchedulerInterface, FlowMatchScheduler
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.t5 import umt5_xxl

# Import Wan2.2 VAE via importlib to avoid wan/ package conflict
_WAN22_ROOT = os.path.join(os.path.dirname(__file__), '..', 'Wan2.2')


def _import_wan22_vae():
    """Import Wan2.2 VAE factory from Wan2.2/wan/modules/vae2_2.py"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "wan22_vae2_2",
        os.path.join(_WAN22_ROOT, "wan", "modules", "vae2_2.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._video_vae


def _import_wan22_model():
    """Import Wan2.2 bidirectional WanModel from Wan2.2/wan/modules/model.py.
    Uses sys.path + temporary package registration to resolve relative imports."""
    import sys
    import importlib
    import importlib.util

    wan22_root = os.path.join(_WAN22_ROOT, "wan")
    modules_dir = os.path.join(wan22_root, "modules")
    pkg_name = "wan22_pkg"
    mod_pkg_name = f"{pkg_name}.modules"

    # Check if already imported
    if f"{mod_pkg_name}.model" in sys.modules:
        return sys.modules[f"{mod_pkg_name}.model"].WanModel

    # Create fake package hierarchy so relative imports resolve
    pkg = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location(pkg_name, os.path.join(wan22_root, "__init__.py"),
                                                submodule_search_locations=[wan22_root])
    )
    sys.modules[pkg_name] = pkg

    mod_pkg = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location(mod_pkg_name, os.path.join(modules_dir, "__init__.py"),
                                                submodule_search_locations=[modules_dir])
    )
    sys.modules[mod_pkg_name] = mod_pkg

    # Load attention module first (dependency of model.py)
    attn_spec = importlib.util.spec_from_file_location(
        f"{mod_pkg_name}.attention",
        os.path.join(modules_dir, "attention.py")
    )
    attn_mod = importlib.util.module_from_spec(attn_spec)
    sys.modules[f"{mod_pkg_name}.attention"] = attn_mod
    attn_spec.loader.exec_module(attn_mod)

    # Load model module
    model_spec = importlib.util.spec_from_file_location(
        f"{mod_pkg_name}.model",
        os.path.join(modules_dir, "model.py")
    )
    model_mod = importlib.util.module_from_spec(model_spec)
    sys.modules[f"{mod_pkg_name}.model"] = model_mod
    model_spec.loader.exec_module(model_mod)

    return model_mod.WanModel


# Default checkpoint path
DEFAULT_CHECKPOINT_PATH = "/cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B"


class Wan22TextEncoder(torch.nn.Module):
    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT_PATH):
        super().__init__()

        self.text_encoder = umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=torch.float32,
            device=torch.device('cpu')
        ).eval().requires_grad_(False)

        t5_path = os.path.join(checkpoint_path, "models_t5_umt5-xxl-enc-bf16.pth")
        self.text_encoder.load_state_dict(
            torch.load(t5_path, map_location='cpu', weights_only=False)
        )

        tokenizer_path = os.path.join(checkpoint_path, "google", "umt5-xxl")
        self.tokenizer = HuggingfaceTokenizer(
            name=tokenizer_path + "/", seq_len=512, clean='whitespace')

    @property
    def device(self):
        return torch.cuda.current_device()

    def forward(self, text_prompts: List[str]) -> dict:
        ids, mask = self.tokenizer(
            text_prompts, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.text_encoder(ids, mask)

        for u, v in zip(context, seq_lens):
            u[v:] = 0.0

        return {"prompt_embeds": context}


class Wan22VAEWrapper(torch.nn.Module):
    """Wraps Wan2.2 VAE (z_dim=48, stride (4,16,16))."""

    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT_PATH):
        super().__init__()

        # 48-element mean/std vectors for Wan2.2 VAE
        mean = [
            -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
            -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
            -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
            -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
            -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
            0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
        ]
        std = [
            0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
            0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
            0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
            0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
            0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
            0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
        ]
        self.mean = torch.tensor(mean, dtype=torch.float32)
        self.std = torch.tensor(std, dtype=torch.float32)

        self.z_dim = 48

        # Load VAE
        _video_vae = _import_wan22_vae()
        vae_path = os.path.join(checkpoint_path, "Wan2.2_VAE.pth")
        self.model = _video_vae(
            pretrained_path=vae_path, z_dim=48, dim=160,
            temperal_downsample=[False, True, True],
        ).eval().requires_grad_(False)

    def encode_to_latent(self, pixel: torch.Tensor) -> torch.Tensor:
        """pixel: [B, C, F, H, W] -> [B, F, 48, H/16, W/16]"""
        device, dtype = pixel.device, pixel.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        output = [
            self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
            for u in pixel
        ]
        output = torch.stack(output, dim=0)
        # [B, C, F, H, W] -> [B, F, C, H, W]
        output = output.permute(0, 2, 1, 3, 4)
        return output

    def decode_to_pixel(self, latent: torch.Tensor, **kwargs) -> torch.Tensor:
        """latent: [B, F, 48, H/16, W/16] -> [B, F, 3, H, W]"""
        # [B, F, C, H, W] -> [B, C, F, H, W]
        zs = latent.permute(0, 2, 1, 3, 4)

        device, dtype = latent.device, latent.dtype
        scale = [self.mean.to(device=device, dtype=dtype),
                 1.0 / self.std.to(device=device, dtype=dtype)]

        output = []
        for u in zs:
            output.append(self.model.decode(u.unsqueeze(0), scale).float().clamp_(-1, 1).squeeze(0))
        output = torch.stack(output, dim=0)
        # [B, C, F, H, W] -> [B, F, C, H, W]
        output = output.permute(0, 2, 1, 3, 4)
        return output

    def encode_image(self, img_tensor: torch.Tensor) -> torch.Tensor:
        """Encode a single image for first-frame anchoring.
        img_tensor: [B, C, H, W] -> [B, 1, 48, H/16, W/16]"""
        # Add temporal dimension: [B, C, 1, H, W]
        pixel = img_tensor.unsqueeze(2)
        return self.encode_to_latent(pixel)


class Wan22DiffusionWrapper(torch.nn.Module):
    """Wraps Wan2.2 CausalWanModel or bidirectional WanModel.
    Same forward() interface as WanDiffusionWrapper."""

    def __init__(
            self,
            model_name=DEFAULT_CHECKPOINT_PATH,
            timestep_shift=5.0,
            is_causal=False,
            local_attn_size=-1,
            sink_size=0
    ):
        super().__init__()

        if is_causal:
            from wan22.modules.causal_model import CausalWanModel
            self.model = CausalWanModel.from_pretrained(
                model_name, local_attn_size=local_attn_size, sink_size=sink_size)
        else:
            WanModel = _import_wan22_model()
            self.model = WanModel.from_pretrained(model_name)
        self.model.eval()

        self.uniform_timestep = not is_causal
        self.is_causal = is_causal

        self.scheduler = FlowMatchScheduler(
            shift=timestep_shift, sigma_min=0.0, extra_one_step=True
        )
        self.scheduler.set_timesteps(1000, training=True)

        # seq_len is dynamic for Wan2.2 — computed from input shape
        self._seq_len = None
        self.post_init()

    def _compute_seq_len(self, shape):
        """Compute seq_len from input tensor shape [B, F, C, H, W].
        After patch embedding with (1,2,2): seq_len = F * (H/2) * (W/2)"""
        _, F, _, H, W = shape
        return F * (H // 2) * (W // 2)

    def enable_gradient_checkpointing(self):
        if hasattr(self.model, '_supports_gradient_checkpointing') and self.model._supports_gradient_checkpointing:
            self.model.enable_gradient_checkpointing()
        elif hasattr(self.model, 'gradient_checkpointing'):
            self.model.gradient_checkpointing = True
        else:
            print(f"Warning: {self.model.__class__.__name__} does not support gradient checkpointing, skipping.")

    def _convert_flow_pred_to_x0(self, flow_pred, xt, timestep):
        original_dtype = flow_pred.dtype
        flow_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(flow_pred.device),
            [flow_pred, xt, self.scheduler.sigmas, self.scheduler.timesteps]
        )
        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        x0_pred = xt - sigma_t * flow_pred
        return x0_pred.to(original_dtype)

    @staticmethod
    def _convert_x0_to_flow_pred(scheduler, x0_pred, xt, timestep):
        original_dtype = x0_pred.dtype
        x0_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(x0_pred.device),
            [x0_pred, xt, scheduler.sigmas, scheduler.timesteps]
        )
        timestep_id = torch.argmin(
            (timesteps.unsqueeze(0) - timestep.unsqueeze(1)).abs(), dim=1)
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        flow_pred = (xt - x0_pred) / sigma_t
        return flow_pred.to(original_dtype)

    def forward(
        self,
        noisy_image_or_video: torch.Tensor,
        conditional_dict: dict,
        timestep: torch.Tensor,
        kv_cache: Optional[List[dict]] = None,
        crossattn_cache: Optional[List[dict]] = None,
        current_start: Optional[int] = None,
        clean_x: Optional[torch.Tensor] = None,
        aug_t: Optional[torch.Tensor] = None,
        cache_start: Optional[int] = None
    ) -> torch.Tensor:
        """
        Args:
            noisy_image_or_video: [B, F, C, H, W]
            timestep: [B, F] for causal or [B, F] for bidirectional (first col used)
            clean_x: [B, F, C, H, W] for teacher forcing
        Returns:
            (flow_pred, pred_x0) both [B, F, C, H, W]
        """
        prompt_embeds = conditional_dict["prompt_embeds"]

        # Compute seq_len dynamically
        seq_len = self._compute_seq_len(noisy_image_or_video.shape)

        # [B, F] -> [B] for bidirectional
        if self.uniform_timestep:
            input_timestep = timestep[:, 0]
        else:
            input_timestep = timestep

        x_in = noisy_image_or_video.permute(0, 2, 1, 3, 4)  # [B,F,C,H,W] -> [B,C,F,H,W]

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            if kv_cache is not None:
                out = self.model(
                    x_in, t=input_timestep, context=prompt_embeds,
                    seq_len=seq_len,
                    kv_cache=kv_cache,
                    crossattn_cache=crossattn_cache,
                    current_start=current_start,
                    cache_start=cache_start
                )
            elif clean_x is not None:
                out = self.model(
                    x_in, t=input_timestep, context=prompt_embeds,
                    seq_len=seq_len,
                    clean_x=clean_x.permute(0, 2, 1, 3, 4),
                    aug_t=aug_t,
                )
            else:
                out = self.model(
                    x_in, t=input_timestep, context=prompt_embeds,
                    seq_len=seq_len
                )

        # Bidirectional WanModel returns List[Tensor] of [C,F,H,W]; causal returns [B,C,F,H,W]
        if isinstance(out, list):
            flow_pred = torch.stack(out, dim=0).permute(0, 2, 1, 3, 4)
        else:
            flow_pred = out.permute(0, 2, 1, 3, 4)

        pred_x0 = self._convert_flow_pred_to_x0(
            flow_pred=flow_pred.flatten(0, 1),
            xt=noisy_image_or_video.flatten(0, 1),
            timestep=timestep.flatten(0, 1)
        ).unflatten(0, flow_pred.shape[:2])

        return flow_pred, pred_x0

    def get_scheduler(self):
        scheduler = self.scheduler
        scheduler.convert_x0_to_noise = types.MethodType(
            SchedulerInterface.convert_x0_to_noise, scheduler)
        scheduler.convert_noise_to_x0 = types.MethodType(
            SchedulerInterface.convert_noise_to_x0, scheduler)
        scheduler.convert_velocity_to_x0 = types.MethodType(
            SchedulerInterface.convert_velocity_to_x0, scheduler)
        self.scheduler = scheduler
        return scheduler

    def post_init(self):
        self.get_scheduler()

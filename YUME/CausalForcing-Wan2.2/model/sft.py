"""
Stage 0: Full-parameter SFT with per-frame action conditioning for Wan2.2 TI2V-5B.

The key innovation is per-frame cross-attention: each latent frame's spatial tokens
attend to [prompt_context | action_i] where action_i is that frame's action embedding.
This is implemented by reshaping the video tokens per-frame before cross-attention,
running batched cross-attention with per-frame context, then reshaping back.
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.wan2_2_wrapper import (
    Wan22DiffusionWrapper,
    Wan22VAEWrapper,
    Wan22TextEncoder,
)
from utils.action_utils import load_action_embeddings


# ---------------------------------------------------------------------------
# Sinusoidal embedding (duplicated from Wan2.2 model.py to avoid fragile imports)
# ---------------------------------------------------------------------------
def _sinusoidal_embedding_1d(dim, position):
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(
        position,
        torch.pow(10000, -torch.arange(half).to(position).div(half)),
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


# ---------------------------------------------------------------------------
# Modified WanModel forward with per-frame action cross-attention
# ---------------------------------------------------------------------------
def sft_wan_forward(model, x, t, context, seq_len, action_embs=None):
    """Modified WanModel forward with per-frame action cross-attention.

    Mirrors WanModel.forward() but inserts per-frame action tokens into the
    cross-attention context so that each frame's spatial tokens attend to
    [prompt_context | action_i].

    Args:
        model: WanModel instance (bidirectional).
        x: input video tensor, iterable of (C, F, H, W) per sample.
        t: (B, seq_len) per-token timestep.
        context: iterable of (L, text_dim) per sample — raw T5 output.
        seq_len: int, padded sequence length.
        action_embs: (B, F, text_dim) per-frame action embeddings (raw T5,
                     4096-dim), or None for standard (no-action) forward.

    Returns:
        List[Tensor]: list of (C_out, F, H', W') per sample.
    """
    device = model.patch_embedding.weight.device
    if model.freqs.device != device:
        model.freqs = model.freqs.to(device)

    # --- Patch embedding ---
    x = [model.patch_embedding(u.unsqueeze(0)) for u in x]
    grid_sizes = torch.stack(
        [torch.tensor(u.shape[2:], dtype=torch.long) for u in x]
    )
    x = [u.flatten(2).transpose(1, 2) for u in x]
    seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
    assert seq_lens.max() <= seq_len
    x = torch.cat(
        [
            torch.cat(
                [u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1
            )
            for u in x
        ]
    )

    B = x.shape[0]
    num_frames = grid_sizes[0, 0].item()
    H_p = grid_sizes[0, 1].item()
    W_p = grid_sizes[0, 2].item()
    frame_tokens = H_p * W_p

    # --- Time embedding (per-token) ---
    with torch.amp.autocast("cuda", dtype=torch.float32):
        e = model.time_embedding(
            _sinusoidal_embedding_1d(model.freq_dim, t.flatten())
            .unflatten(0, (B, seq_len))
            .float()
        )
        e0 = model.time_projection(e).unflatten(2, (6, model.dim))
        assert e.dtype == torch.float32 and e0.dtype == torch.float32

    # --- Text context projection ---
    text_context = model.text_embedding(
        torch.stack(
            [
                torch.cat(
                    [u, u.new_zeros(model.text_len - u.size(0), u.size(1))]
                )
                for u in context
            ]
        )
    )  # (B, text_len, dim)

    # --- Per-frame action context ---
    per_frame_ctx = None
    if action_embs is not None:
        # Project actions through the same text_embedding MLP
        action_proj = model.text_embedding(action_embs)  # (B, F, dim)

        # Tile text for each frame and append action token
        # (B, text_len, dim) -> (B*F, text_len, dim)
        text_expanded = (
            text_context.unsqueeze(1)
            .expand(B, num_frames, model.text_len, model.dim)
            .reshape(B * num_frames, model.text_len, model.dim)
        )
        # (B, F, dim) -> (B*F, 1, dim)
        action_flat = action_proj.reshape(B * num_frames, 1, model.dim)
        # (B*F, text_len+1, dim)
        per_frame_ctx = torch.cat([text_expanded, action_flat], dim=1)

    # --- Transformer blocks ---
    for block in model.blocks:
        if per_frame_ctx is not None:
            x = _sft_block_forward(
                block,
                x,
                e0,
                seq_lens,
                grid_sizes,
                model.freqs,
                text_context,
                per_frame_ctx,
                num_frames=num_frames,
                frame_tokens=frame_tokens,
            )
        else:
            x = block(
                x,
                e=e0,
                seq_lens=seq_lens,
                grid_sizes=grid_sizes,
                freqs=model.freqs,
                context=text_context,
                context_lens=None,
            )

    # --- Head ---
    x = model.head(x, e)

    # --- Unpatchify ---
    x = model.unpatchify(x, grid_sizes)
    return [u.float() for u in x]


def _sft_block_forward(
    block,
    x,
    e0,
    seq_lens,
    grid_sizes,
    freqs,
    text_context,
    per_frame_ctx,
    num_frames,
    frame_tokens,
):
    """WanAttentionBlock forward with per-frame cross-attention.

    Self-attention is global (all frames attend to all frames, unchanged).
    Cross-attention is per-frame: reshape (B, F*HW, dim) -> (B*F, HW, dim),
    attend to per-frame context (B*F, L+1, dim), reshape back.
    FFN is per-token (unchanged).
    """
    B = x.shape[0]
    actual_len = num_frames * frame_tokens

    # --- Modulation ---
    assert e0.dtype == torch.float32
    with torch.amp.autocast("cuda", dtype=torch.float32):
        e = (block.modulation.unsqueeze(0) + e0).chunk(6, dim=2)

    # --- Self-attention (global, unchanged) ---
    y = block.self_attn(
        block.norm1(x).float() * (1 + e[1].squeeze(2)) + e[0].squeeze(2),
        seq_lens,
        grid_sizes,
        freqs,
    )
    with torch.amp.autocast("cuda", dtype=torch.float32):
        x = x + y * e[2].squeeze(2)

    # --- Per-frame cross-attention ---
    # Extract active tokens and reshape by frame
    x_active = x[:, :actual_len, :].reshape(
        B * num_frames, frame_tokens, -1
    )  # (B*F, HW, dim)

    # Cross-attention: each frame attends to its own [prompt | action]
    cross_out = block.cross_attn(
        block.norm3(x_active), per_frame_ctx, None
    )  # (B*F, HW, dim)

    # Reshape back to (B, F*HW, dim) and add as residual
    cross_out_flat = cross_out.reshape(B, actual_len, -1)
    cross_out_padded = torch.zeros_like(x)
    cross_out_padded[:, :actual_len, :] = cross_out_flat
    x = x + cross_out_padded

    # --- FFN (per-token, unchanged) ---
    y = block.ffn(
        block.norm2(x).float() * (1 + e[4].squeeze(2)) + e[3].squeeze(2)
    )
    with torch.amp.autocast("cuda", dtype=torch.float32):
        x = x + y * e[5].squeeze(2)

    return x


# ---------------------------------------------------------------------------
# SFT Model
# ---------------------------------------------------------------------------
class SFTModel22(nn.Module):
    """Stage 0 SFT model with per-frame action conditioning for Wan2.2 TI2V-5B.

    Key differences from CausalDiffusion22:
    - Uses bidirectional WanModel (is_causal=False)
    - Only has generator + text_encoder + vae (no real_score / fake_score)
    - Implements per-frame action cross-attention via sft_wan_forward
    - Supports I2V / T2V alternating training
    """

    def __init__(self, args, device):
        super().__init__()
        self.device = device
        self.args = args
        self.dtype = (
            torch.bfloat16
            if getattr(args, "mixed_precision", True)
            else torch.float32
        )

        self._initialize_models(args, device)

        # Training params
        self.num_train_timestep = getattr(args, "num_train_timestep", 1000)

        # Load pre-computed action embeddings: (num_actions, 4096)
        action_emb_path = getattr(args, "action_embeddings_path", None)
        if action_emb_path:
            self.register_buffer(
                "action_embeddings",
                load_action_embeddings(action_emb_path, device="cpu"),
                persistent=False,
            )
        else:
            self.action_embeddings = None

    def _initialize_models(self, args, device):
        checkpoint_path = getattr(args, "model_kwargs", {}).get(
            "model_name",
            "/cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B",
        )

        # Bidirectional generator (NOT causal) — full SFT
        self.generator = Wan22DiffusionWrapper(
            **getattr(args, "model_kwargs", {}), is_causal=False
        )
        self.generator.model.requires_grad_(True)

        if getattr(args, "gradient_checkpointing", False):
            self.generator.enable_gradient_checkpointing()

        # Text encoder (frozen)
        self.text_encoder = Wan22TextEncoder(
            checkpoint_path=checkpoint_path
        )
        self.text_encoder.requires_grad_(False)

        # VAE (frozen, used for on-the-fly encoding during training)
        self.vae = Wan22VAEWrapper(checkpoint_path=checkpoint_path)
        self.vae.requires_grad_(False)

        # Scheduler
        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

    # ------------------------------------------------------------------
    # Per-token timestep construction (matches Wan2.2 I2V convention)
    # ------------------------------------------------------------------
    def _build_per_token_timestep(
        self, ts_values, is_i2v, num_frames, H_lat, W_lat, seq_len
    ):
        """Build (B, seq_len) per-token timestep.

        For I2V: first-frame tokens get t=0, rest get sampled t.
        For T2V: all tokens get sampled t.
        Matches the mask2[:, ::2, ::2] * timestep convention in Wan2.2.
        """
        B = ts_values.shape[0]
        device = ts_values.device

        # Frame mask: (F, H', W') after patch-embed stride (1, 2, 2)
        mask = torch.ones(
            num_frames, H_lat // 2, W_lat // 2, device=device
        )
        if is_i2v:
            mask[0] = 0  # first frame = clean

        mask_flat = mask.flatten()  # (F * H' * W',)

        per_token_ts = []
        for b in range(B):
            ts = mask_flat * ts_values[b]
            # Pad to seq_len (padding tokens get full timestep)
            ts_padded = torch.cat(
                [ts, ts.new_ones(seq_len - ts.size(0)) * ts_values[b]]
            )
            per_token_ts.append(ts_padded)
        return torch.stack(per_token_ts)  # (B, seq_len)

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------
    def generator_loss(
        self,
        clean_latent: torch.Tensor,
        prompt_embeds: torch.Tensor,
        action_indices: torch.Tensor,
        is_i2v: bool,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute flow-matching SFT loss with per-frame action conditioning.

        Args:
            clean_latent: (B, F, C, H, W) clean video latent from VAE.
            prompt_embeds: (B, 512, 4096) T5 text embeddings.
            action_indices: (B, F) integer action indices into ACTION_VOCAB.
            is_i2v: if True, condition on first frame (I2V); else T2V.

        Returns:
            (loss, log_dict)
        """
        B, num_frames, C, H_lat, W_lat = clean_latent.shape
        seq_len = self.generator._compute_seq_len(
            clean_latent.permute(0, 2, 1, 3, 4).shape
        )  # F * (H/2) * (W/2)

        # --- Sample timestep (one per sample) ---
        ts_index = torch.randint(
            0, self.num_train_timestep, (B,), device=self.device
        )
        ts_values = self.scheduler.timesteps[ts_index].to(
            dtype=self.dtype, device=self.device
        )

        # --- Per-frame timestep for noise (all frames same t) ---
        frame_ts = ts_values.unsqueeze(1).expand(B, num_frames).contiguous()

        # --- Per-token timestep for model (I2V: first frame t=0) ---
        per_token_ts = self._build_per_token_timestep(
            ts_values, is_i2v, num_frames, H_lat, W_lat, seq_len
        ).to(dtype=self.dtype, device=self.device)

        # --- Add noise ---
        noise = torch.randn_like(clean_latent)
        noisy_latent = self.scheduler.add_noise(
            clean_latent.flatten(0, 1),
            noise.flatten(0, 1),
            frame_ts.flatten(0, 1),
        ).unflatten(0, (B, num_frames))

        # For I2V: override first frame to be clean
        if is_i2v:
            noisy_latent = noisy_latent.clone()
            noisy_latent[:, 0] = clean_latent[:, 0]

        # --- Training target: flow = noise - clean ---
        target = self.scheduler.training_target(clean_latent, noise, frame_ts)

        # --- Look up action embeddings ---
        if self.action_embeddings is not None:
            action_embs = self.action_embeddings.to(
                device=self.device, dtype=self.dtype
            )[action_indices]  # (B, F, 4096)
        else:
            action_embs = None

        # --- Forward through modified WanModel ---
        x_in = noisy_latent.permute(0, 2, 1, 3, 4)  # -> (B, C, F, H, W)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = sft_wan_forward(
                model=self.generator.model,
                x=x_in,
                t=per_token_ts,
                context=prompt_embeds,
                seq_len=seq_len,
                action_embs=action_embs,
            )

        # List[(C,F,H,W)] -> (B, F, C, H, W)
        flow_pred = torch.stack(out, dim=0).permute(0, 2, 1, 3, 4)

        # --- Loss ---
        loss = F.mse_loss(
            flow_pred.float(), target.float(), reduction="none"
        ).mean(dim=(2, 3, 4))  # (B, F)

        # Apply timestep-dependent training weight
        weight = self.scheduler.training_weight(
            frame_ts.flatten(0, 1)
        ).unflatten(0, (B, num_frames))
        loss = loss * weight

        if is_i2v:
            # Mask out first frame (conditioning frame, no loss)
            loss[:, 0] = 0
            loss = loss.sum() / (B * (num_frames - 1))
        else:
            loss = loss.mean()

        # --- Logging ---
        with torch.no_grad():
            pred_x0 = self.generator._convert_flow_pred_to_x0(
                flow_pred.flatten(0, 1),
                noisy_latent.flatten(0, 1),
                frame_ts.flatten(0, 1),
            ).unflatten(0, (B, num_frames))

        log_dict = {
            "x0": clean_latent.detach(),
            "x0_pred": pred_x0.detach(),
        }
        return loss, log_dict

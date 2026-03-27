# Causal Forcing → Wan2.2 5B TI2V Porting Summary

## Overview

This document describes all changes made to port **Causal Forcing** from **Wan2.1 1.3B T2V** to **Wan2.2 5B TI2V** (Text+Image to Video).

**Checkpoint**: `/cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B/`

---

## Key Architectural Differences: Wan2.1 vs Wan2.2

| Aspect | Wan2.1 1.3B | Wan2.2 5B TI2V |
|--------|-------------|----------------|
| dim / heads | 1536 / 12 | 3072 / 24 |
| head_dim | 128 | 128 (same) |
| in_dim / out_dim | 16 / 16 | 48 / 48 |
| layers | 30 | 30 (same) |
| VAE z_dim | 16 | 48 |
| VAE stride | (4, 8, 8) | (4, 16, 16) |
| frame_seqlen | 1560 (hardcoded) | Dynamic (resolution-dependent) |
| Scheduler shift | 8.0 | 5.0 |
| Image conditioning | CLIP features → MLPProj | VAE-encoded first frame + mask anchoring |
| Cross-attn | Separate T2V/I2V classes | Unified WanCrossAttention |

### Critical Changes

1. **Dynamic frame_seqlen**: For 1280×704: `(704/16/2) × (1280/16/2) = 22 × 40 = 880` tokens/frame
2. **Image Conditioning (TI2V)**: No CLIP encoder. First frame is VAE-encoded and anchored with t=0. Maps to `independent_first_frame=True`.
3. **Per-token Timestep**: Wan2.2 bidirectional model uses `[B, seq_len]` timestep. The causal model converts per-frame `[B, F]` to per-token internally.

---

## Files Created

### 1. `wan22/__init__.py` & `wan22/modules/__init__.py`
Empty package init files.

### 2. `wan22/modules/causal_model.py` — Core Causal Transformer
Adapted from `wan/modules/causal_model.py` (Wan2.1) for Wan2.2 architecture.

**Key classes:**
- `causal_rope_apply()` — returns `.float()` (Wan2.2 convention)
- `CausalWanSelfAttention` — dynamic frame_seqlen (no hardcoded max_attention_size=32760), 24 heads
- `CausalWanCrossAttention` — standalone nn.Module with KV cache support, matching attribute names for weight loading compatibility
- `CausalWanAttentionBlock` — per-frame modulation with unflatten/flatten pattern
- `CausalHead` — per-frame modulation output head
- `CausalWanModel` — supports `model_type='t2v'` and `'ti2v'`, with `_forward_train` and `_forward_inference` paths

**Imports from `wan.modules.model`** (shared Wan2.1/2.2 utilities): `sinusoidal_embedding_1d`, `rope_params`, `WanRMSNorm`, `WanLayerNorm`, `Head`, `attention`

**Weight loading**: All layer attribute names match bidirectional `WanModel` → `from_pretrained()` loads checkpoint directly.

### 3. `utils/wan2_2_wrapper.py` — Wan2.2 Wrappers
Same interface as `utils/wan_wrapper.py`.

- `Wan22TextEncoder` — configurable checkpoint path, same UMT5-XXL
- `Wan22VAEWrapper` — z_dim=48, 48-element mean/std vectors, uses `importlib.util` to load VAE from `Wan2.2/wan/modules/vae2_2.py`
- `Wan22DiffusionWrapper` — FlowMatchScheduler(shift=5.0), dynamic seq_len from input shape, routes to CausalWanModel or bidirectional WanModel

### 4. `model/base_wan2_2.py` — Wan2.2 Base Model Classes
- `BaseModel22` — overrides `_initialize_models()` for Wan2.2 wrappers, computes `frame_seq_length` from config
- `SelfForcingModel22` — full `_run_generator()` with Wan2.2 pipeline params (num_heads=24, etc.)
- `TeacherForcingModel22` — same pattern for teacher forcing
- `BidirectionalModel22` — same pattern for bidirectional
- `compute_frame_seq_length()` — utility function

### 5. `model/diffusion_wan2_2.py` — Stage 1: AR Diffusion with Teacher Forcing
`CausalDiffusion22(BaseModel22)` — mirrors `CausalDiffusion` but uses Wan2.2 wrappers. Identical loss computation logic.

### 6. `model/ode_regression_wan2_2.py` — Stage 2a: ODE Regression
`ODERegression22(BaseModel22)` — mirrors `ODERegression`. Takes precomputed ODE trajectories with shape `[B, steps, 31, 48, H', W']`.

### 7. `model/naive_consistency_wan2_2.py` — Stage 2b: Consistency Distillation
`NaiveConsistency22(BaseModel22)` — mirrors `NaiveConsistency`. Dynamic frame count (31 latent frames), FlowMatchScheduler(shift=5.0), discrete_cd_N=48.

### 8. `model/dmd_wan2_2.py` — Stage 3: DMD
`DMD22(SelfForcingModel22)` — mirrors `DMD`. Self-forcing backward simulation with Wan2.2 params. `num_training_frames=31`.

### 9. Config Files (`configs/wan2_2_*.yaml`)
- `wan2_2_ar_diffusion_tf_framewise.yaml` — Stage 1
- `wan2_2_causal_ode_framewise.yaml` — Stage 2a
- `wan2_2_causal_cd_framewise.yaml` — Stage 2b
- `wan2_2_causal_forcing_dmd_framewise.yaml` — Stage 3

Key differences from Wan2.1 configs:
```yaml
model_version: "wan2.2"
image_or_video_shape: [1, 31, 48, 22, 40]  # was [1, 21, 16, 60, 104]
num_training_frames: 31                      # was 21
model_kwargs:
  model_name: /cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B
  timestep_shift: 5.0
```

---

## Files Modified

### 10. `pipeline/self_forcing_training.py`
Added constructor params: `frame_seq_length=1560`, `num_heads=12`, `head_dim=128`, `num_transformer_blocks=30`. KV cache init uses these instead of hardcoded values. Backward compatible.

### 11. `pipeline/teacher_forcing_training.py`
Same parameterization as self_forcing_training.py.

### 12. `pipeline/bidirectional_training.py`
Same parameterization.

### 13. `pipeline/causal_inference.py` (CausalInferencePipeline)
- Added `num_heads`, `head_dim`, `num_transformer_blocks`, `frame_seq_length` from args (defaults to Wan2.1 values)
- KV cache uses `self.num_heads` and `self.head_dim` instead of hardcoded `12, 128`
- Cross-attn cache uses same parameterization

### 14. `pipeline/causal_diffusion_inference.py` (CausalDiffusionInferencePipeline)
Same parameterization as causal_inference.py.

### 15. `model/__init__.py`
Added exports: `CausalDiffusion22`, `ODERegression22`, `NaiveConsistency22`, `DMD22`.

### 16. `train.py`
Added `_patch_model_class_for_wan22()` — when `config.model_version == "wan2.2"`, monkey-patches trainer modules to use Wan2.2 model classes. Same trainer classes (`DiffusionTrainer`, `ODETrainer`, etc.) work with Wan2.2 models.

### 17. `inference.py`
- Added `_is_wan22()` helper
- When `model_version == "wan2.2"`, creates Wan2.2 wrappers (generator, text_encoder, VAE) and passes to pipeline
- Dynamic noise shape from `image_or_video_shape` config (48 channels, different spatial dims)

---

## Implementation Plan (from plan file)

### Three-Stage Training Pipeline

| Stage | Wan2.1 Class | Wan2.2 Class | Config |
|-------|-------------|-------------|--------|
| 1: AR Diffusion | `CausalDiffusion` | `CausalDiffusion22` | `wan2_2_ar_diffusion_tf_framewise.yaml` |
| 2a: ODE Regression | `ODERegression` | `ODERegression22` | `wan2_2_causal_ode_framewise.yaml` |
| 2b: Consistency Distillation | `NaiveConsistency` | `NaiveConsistency22` | `wan2_2_causal_cd_framewise.yaml` |
| 3: DMD | `DMD` | `DMD22` | `wan2_2_causal_forcing_dmd_framewise.yaml` |

### Training Commands

**Stage 1 – AR Diffusion:**
```bash
torchrun --nnodes=8 --nproc_per_node=8 --rdzv_id=5235 \
  --rdzv_backend=c10d --rdzv_endpoint $MASTER_ADDR \
  train.py --config_path configs/wan2_2_ar_diffusion_tf_framewise.yaml \
  --logdir logs/wan2_2_ar_diffusion_framewise
```

**Stage 2a – ODE Regression:**
```bash
torchrun --nnodes=8 --nproc_per_node=8 --rdzv_id=5235 \
  --rdzv_backend=c10d --rdzv_endpoint $MASTER_ADDR \
  train.py --config_path configs/wan2_2_causal_ode_framewise.yaml \
  --logdir logs/wan2_2_causal_ode_framewise
```

**Stage 2b – Consistency Distillation (alternative, no ODE data needed):**
```bash
torchrun --nnodes=8 --nproc_per_node=8 --rdzv_id=5235 \
  --rdzv_backend=c10d --rdzv_endpoint $MASTER_ADDR \
  train.py --config_path configs/wan2_2_causal_cd_framewise.yaml \
  --logdir logs/wan2_2_causal_cd_framewise
```

**Stage 3 – DMD:**
```bash
torchrun --nnodes=8 --nproc_per_node=8 --rdzv_id=5235 \
  --rdzv_backend=c10d --rdzv_endpoint $MASTER_ADDR \
  train.py --config_path configs/wan2_2_causal_forcing_dmd_framewise.yaml \
  --logdir logs/wan2_2_causal_forcing_dmd_framewise
```

### Inference

```bash
python inference.py \
  --config_path configs/wan2_2_causal_forcing_dmd_framewise.yaml \
  --output_folder output/wan2_2_framewise \
  --checkpoint_path checkpoints/wan2_2_framewise/causal_forcing.pt \
  --data_path prompts/demos.txt \
  --num_output_frames 31 \
  --use_ema
```

---

## Memory Considerations

The 5B model is ~4× larger than 1.3B. KV cache for 31 frames at 880 tokens/frame with 24 heads:
- Per-layer: `31 × 880 × 24 × 128 × 2 (K+V) × 2 bytes ≈ 326 MB`
- 30 layers: ~9.5 GB per batch element
- May need `local_attn_size` to fit in GPU memory, or use FSDP aggressively.

---

## Design Decisions

1. **Shared utilities from Wan2.1**: `sinusoidal_embedding_1d`, `rope_params`, `WanRMSNorm`, `WanLayerNorm`, `attention` are identical between Wan2.1 and Wan2.2. Imported from `wan.modules.model` to avoid the package name conflict.

2. **`importlib.util` for Wan2.2-specific code**: Both `wan/` and `Wan2.2/wan/` use the `wan` package name. Used `importlib.util.spec_from_file_location()` in wrappers for Wan2.2 VAE and bidirectional WanModel.

3. **Backward-compatible pipeline parameterization**: Added `num_heads`, `head_dim`, `frame_seq_length`, `num_transformer_blocks` as constructor params with Wan2.1 defaults. No breaking changes for existing Wan2.1 code.

4. **Monkey-patching in train.py**: Rather than duplicating all trainer logic, `_patch_model_class_for_wan22()` swaps model classes at import time. Same trainers work for both architectures.

5. **No loss computation duplication**: All loss computation logic (MSE, flow matching, DMD grad) is model-agnostic. Only `_initialize_models()` differs between Wan2.1 and Wan2.2 variants.

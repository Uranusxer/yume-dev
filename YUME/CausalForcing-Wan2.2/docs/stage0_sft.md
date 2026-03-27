# Stage 0: SFT with Per-Frame Action Conditioning

Full-parameter supervised fine-tuning for Wan2.2 TI2V-5B, teaching the model to follow per-latent-frame keyboard/mouse actions (WASD + mouse rotation).

## Overview

- **Model**: Wan2.2 TI2V-5B (bidirectional, NOT causal)
- **Resolution**: 704x1280 (720P), 121 video frames -> 31 latent frames
- **Action vocab**: 45 combinatorial actions (WASD movement x mouse rotation)
- **Training**: I2V and T2V alternating steps (even=I2V, odd=T2V)
- **Action injection**: Per-frame cross-attention — each latent frame's tokens attend to `[prompt | action_i]`

## Prerequisites

1. Wan2.2 TI2V-5B checkpoint at the path specified in `configs/sft_5b.yaml`
2. Pre-computed action embeddings (see Step 1 below)
3. Training data in manifest format (see Data Format below)

## Quick Start

### Step 1: Pre-compute action embeddings

Run once. Encodes all 45 action descriptions via T5 and saves to disk.

```bash
python scripts/precompute_action_embeddings.py \
    --checkpoint_path /cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B \
    --output data/action_embeddings.pt
```

### Step 2: Prepare training data

Use `scripts/preprocess_sft_data.py` to process raw Sekai videos into training format.

**Mode A: From raw 60s videos + npz trajectories**
```bash
python scripts/preprocess_sft_data.py \
    --mode raw \
    --video_dir /path/to/sekai/videos \
    --npz_dir /path/to/sekai/trajectories \
    --output_dir data/sft_720p \
    --checkpoint_path /cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B \
    --clip_frames 121 \
    --resolution 704 1280
```

**Mode B: From pre-cut mp4_frame directory** (e.g. output of `prepare_real_walking_hq.py`)
```bash
python scripts/preprocess_sft_data.py \
    --mode mp4_frame \
    --input_dir /path/to/mp4_frame \
    --output_dir data/sft_720p \
    --checkpoint_path /cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B \
    --clip_frames 121 \
    --resolution 704 1280
```

**Two-stage processing** (cut first, encode later):
```bash
# Stage A: Cut videos + compute actions only (no GPU needed)
python scripts/preprocess_sft_data.py \
    --mode raw --video_dir ... --npz_dir ... \
    --output_dir data/sft_720p --skip_vae

# Stage B: VAE encode (needs GPU)
python scripts/preprocess_sft_data.py \
    --mode mp4_frame --input_dir data/sft_720p/clips \
    --output_dir data/sft_720p \
    --checkpoint_path /cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B
```

The script outputs:
```
data/sft_720p/
  latents/          # Pre-encoded VAE latents (.pt files)
    {name}.pt       # {"clean_latent": tensor(31, 48, 44, 80)}
  clips/            # Intermediate video clips (raw mode only)
  manifest.json     # Training manifest for SFTDataset
  clips_with_actions.json  # Debug: all clips with action labels
```

**Manifest format** (`manifest.json`):
```json
[
  {
    "latent_path": "data/sft_720p/latents/0000.pt",
    "prompt": "a forest path with dappled sunlight",
    "actions": [44, 4, 4, 0, 0, 0, 1, 1, 1, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 44]
  }
]
```

Key fields:
- `latent_path`: `.pt` file with `{"clean_latent": tensor(31, 48, 44, 80)}`
- `prompt`: text description of the scene
- `actions`: 31 integers, indices into `ACTION_VOCAB`

**Key parameters:**
- `--frame_interval 4`: Each action covers 4 video frames = 1 latent frame (default, matches VAE temporal stride)
- `--frame_interval 12`: Each action covers 12 video frames = 3 latent frames (for coarser control)
- `--move_threshold`: Translation sensitivity (default 0.01)
- `--rot_threshold_deg`: Rotation sensitivity in degrees (default 1.0)

### Step 3: Train

```bash
# Edit configs/sft_5b.yaml to set data_manifest and action_embeddings_path

# 8 GPUs, single node
bash scripts/run_sft.sh

# Or with custom options
CONFIG_PATH=configs/sft_5b.yaml LOGDIR=logs/my_run NGPUS=8 bash scripts/run_sft.sh
```

Checkpoints are saved to `$LOGDIR/checkpoint_model_XXXXXX/model.pt` every `log_iters` steps.

## Action Vocabulary

45 actions from the combination of movement (WASD) and camera rotation (mouse):

| Index | Action | Description |
|-------|--------|-------------|
| 0 | W+ML | forward, turns left |
| 1 | W+MR | forward, turns right |
| 2 | W+MU | forward, looks up |
| 3 | W+MD | forward, looks down |
| 4 | W | forward |
| 5 | A+ML | left, turns left |
| ... | ... | ... |
| 44 | IDLE | camera stays still |

Full list: `python -c "from utils.action_utils import ACTION_VOCAB; print(list(enumerate(ACTION_VOCAB)))"`

## Architecture

### Per-frame cross-attention

Standard Wan2.2 cross-attention: all video tokens attend to the same text context.

SFT modification (in `model/sft.py`):
1. Self-attention: **unchanged** (global across all frames)
2. Cross-attention: reshape `(B, F*HW, dim)` -> `(B*F, HW, dim)`, each frame attends to its own `[prompt | action_i]` context `(B*F, 513, dim)`, then reshape back
3. FFN: **unchanged** (per-token)

This means each frame's spatial tokens only see their own action token, while self-attention still allows inter-frame communication.

### I2V vs T2V

- **I2V** (even steps): first latent frame = clean image (timestep=0), loss computed on frames 1-30 only
- **T2V** (odd steps): all frames noisy, loss on all frames

Per-token timestep follows the Wan2.2 convention: `mask[:, ::2, ::2] * timestep` where mask[0]=0 for I2V.

## Files

```
model/sft.py                 # SFTModel22, sft_wan_forward, _sft_block_forward
trainer/sft.py                # SFTTrainer (training loop)
utils/action_utils.py         # ACTION_VOCAB, T5 pre-computation, camera->action mapping
utils/sft_dataset.py          # SFTDataset (JSON manifest)
configs/sft_5b.yaml           # Training config
scripts/precompute_action_embeddings.py  # Offline T5 action embedding
scripts/preprocess_sft_data.py           # Data preprocessing pipeline
scripts/run_sft.sh                       # Training launch script
```

## Config Reference

Key fields in `configs/sft_5b.yaml`:

| Field | Default | Description |
|-------|---------|-------------|
| `data_manifest` | `data/sft_manifest.json` | Path to JSON manifest |
| `action_embeddings_path` | `data/action_embeddings.pt` | Pre-computed T5 action embeddings |
| `lr` | 2e-5 | Learning rate |
| `batch_size` | 1 | Per-GPU batch size |
| `max_steps` | 50000 | Total training steps |
| `log_iters` | 500 | Checkpoint save interval |
| `sharding_strategy` | hybrid_full | FSDP sharding |
| `ema_weight` | 0.999 | EMA decay (0 to disable) |
| `ema_start_step` | 1000 | Start EMA after this step |
| `model_kwargs.model_name` | ... | Wan2.2 checkpoint path |
| `model_kwargs.timestep_shift` | 5.0 | Flow matching shift |

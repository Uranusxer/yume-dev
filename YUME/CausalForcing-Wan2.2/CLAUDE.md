# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Causal Forcing** is a research project for real-time interactive video generation via autoregressive diffusion distillation. It builds on Wan2.1 (and Wan2.2) video diffusion transformers to enable few-step, streaming video generation on a single RTX 4090 (81 frames at 480×832 resolution).

Paper: arXiv:2602.02214

## Installation

```bash
conda create -n causal_forcing python=3.10 -y
conda activate causal_forcing
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
pip install flash-attn --no-build-isolation
python setup.py develop
```

## Inference

**T2V frame-wise (recommended for dynamics):**
```bash
python inference.py \
  --config_path configs/causal_forcing_dmd_framewise.yaml \
  --output_folder output/framewise \
  --checkpoint_path checkpoints/framewise/causal_forcing.pt \
  --data_path prompts/demos.txt \
  --use_ema
```

**T2V chunk-wise (more stable):**
```bash
python inference.py \
  --config_path configs/causal_forcing_dmd_chunkwise.yaml \
  --output_folder output/chunkwise \
  --checkpoint_path checkpoints/chunkwise/causal_forcing.pt \
  --data_path prompts/demos.txt
```

**I2V (image-to-video):** add `--i2v` and point `--data_path` to a folder of image+prompt pairs.

## Training (3 Stages)

All training uses `torchrun` across 8×8 GPUs. Replace `$MASTER_ADDR` with the head node address.

**Stage 1 – AR Diffusion:**
```bash
torchrun --nnodes=8 --nproc_per_node=8 --rdzv_id=5235 \
  --rdzv_backend=c10d --rdzv_endpoint $MASTER_ADDR \
  train.py --config_path configs/ar_diffusion_tf_framewise.yaml \
  --logdir logs/ar_diffusion_framewise
```

**Stage 2 – ODE Regression** (requires pre-generated ODE data) or **Consistency Distillation** (no ODE data needed):
```bash
# ODE path
train.py --config_path configs/causal_ode_framewise.yaml ...
# CD alternative
train.py --config_path configs/causal_cd_framewise.yaml ...
```

**Stage 3 – DMD (final):**
```bash
train.py --config_path configs/causal_forcing_dmd_framewise.yaml ...
```

Replace `framewise` with `chunkwise` in config names for the chunk-wise variant.

**ODE data generation** (prerequisite for Stage 2 ODE path):
```bash
torchrun --nproc_per_node=8 get_causal_ode_data_framewise.py \
  --generator_ckpt checkpoints/framewise/ar_diffusion.pt \
  --rawdata_path dataset/clean_data \
  --output_folder dataset/ODE6KCausal_framewise_latents
```

## Architecture

### Three-Stage Training Pipeline

| Stage | Class | Config prefix | Purpose |
|-------|-------|---------------|---------|
| 1 | `CausalDiffusion` (`model/diffusion.py`) | `ar_diffusion_tf_*` | AR diffusion with teacher forcing |
| 2a | `ODERegression` (`model/ode_regression.py`) | `causal_ode_*` | ODE trajectory distillation |
| 2b | `NaiveConsistency` (`model/naive_consistency.py`) | `causal_cd_*` | Consistency distillation (no ODE data) |
| 3 | `DMD` (`model/dmd.py`) | `causal_forcing_dmd_*` | Distribution matching distillation |

### Key Directories

- **`model/`** – Model classes (`base.py` defines `BaseModel`/`SelfForcingModel`; each stage subclasses it)
- **`trainer/`** – Training loop orchestrators, one per stage (`diffusion.py`, `ode.py`, `distillation.py`, `naive_cd.py`)
- **`pipeline/`** – Inference pipelines (`causal_inference.py` for few-step; `causal_diffusion_inference.py` for multi-step diffusion)
- **`configs/`** – YAML configs; `default_config.yaml` defines base hyperparameters (21 training frames, 81 inference frames, 480×832)
- **`utils/`** – Datasets (`dataset.py`), FlowMatchScheduler (`scheduler.py`), FSDP helpers (`distributed.py`), Wan wrappers (`wan_wrapper.py`)
- **`wan/`** – Wan2.1 foundation model code (transformer, VAE, text encoder)
- **`Wan2.2/`** – Wan2.2 integration (MoE architecture, speech-to-video, character animation)
- **`long_video/`** – Rolling Forcing extension for minute-length video generation

### Model Components

- **Generator** – Causal diffusion transformer (Wan2.1/2.2 base with causal attention masking)
- **Real score model** – Bidirectional teacher used during DMD stage
- **Fake score model** – Discriminator-like component for adversarial distribution matching
- **VAE** – Video VAE with 8×8×4 spatial compression
- **Text encoder** – CLIP-based conditioning

### Frame-wise vs Chunk-wise

- **Frame-wise**: generates one frame at a time autoregressively → higher motion dynamics
- **Chunk-wise**: generates groups of frames → more temporally stable, better detail consistency

Both variants share the same training stages and config structure; select via config filename suffix.

### Inference Optimization

KV-cache is managed in `pipeline/causal_inference.py`. The pipeline stores key-value attention states across autoregressive steps to avoid redundant computation during real-time streaming generation.

## Config System

Configs use OmegaConf/YAML with `default_config.yaml` as the base. Training scripts accept `--config_path` and `--logdir`. Key hyperparameters in `default_config.yaml`: `num_train_frames`, `num_inference_frames`, `resolution`, `guidance_scale`, `num_inference_steps`.

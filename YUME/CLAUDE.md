# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Yume is an interactive world generation model that creates videos from text, images, or video inputs. Built on Alibaba's Wan2.1 framework with FastVideo optimizations, it uses diffusion transformers (DiT) for video generation.

## Essential Commands

### Environment Setup
```bash
./env_setup.sh fastvideo          # Install torch, flash-attn, diffusers
pip install -r requirements.txt
pip install -e .                  # Install fastvideo package
```

### Code Formatting (Run Before Commits)
```bash
bash format.sh                    # Format changed files (yapf, ruff, codespell, isort)
bash format.sh --all              # Format entire codebase
bash format.sh --files <files>    # Format specific files
```

### Inference
```bash
bash scripts/inference/sample_5b.sh       # 5B model (720p)
bash scripts/inference/sample.sh          # Standard ODE sampling
bash scripts/inference/sample_tts.sh      # SDE-based sampling
```

### Training
```bash
bash scripts/finetune/finetune.sh         # MVDT distillation (requires 16+ A100s)
```

### Web Demo
```bash
python webapp_single_gpu_v2.py            # Flask single-GPU server
python demo/gradio_web_demo.py            # Gradio interface
```

## Architecture

### Core Packages

- **fastvideo/**: Main inference and training package
  - `sample/`: Inference entry points (sample.py, sample_5b.py, sample_tts.py)
  - `models/`: Model architectures
  - `distill/`: Distillation code
  - `utils/`: Checkpoint, FSDP, validation utilities

- **wan23/**: Alibaba Wan 2.1 framework
  - `modules/`: Core layers (model.py, attention.py, VAE, T5)
  - `configs/`: Model configurations (5B, 14B variants)
  - `distributed/`: FSDP & sequence parallelism
  - `text2video.py`, `image2video.py`, `textimage2video.py`: Pipeline classes

- **hyvideo/**: HunyuanVideo model components
- **ADD/**: Upsampling and super-resolution

### Import System

The project uses `import_shim.py` for dynamic imports and backward compatibility. Scripts using wan23 modules should call:
```python
from import_shim import ensure_packages, WAN_CONFIGS
ensure_packages()  # Must be called before wan23 imports
```

The shim aliases `wan` → `wan23` for backward compatibility.

### Pipeline Flow

Image/Text → T5 Encoder → VAE Encoding → Transformer Diffusion → VAE Decoding → Video

### Model Configuration

Configs are in `wan23/configs/`:
- `wan_ti2v_5B.py`: Yume-5B (3072 dim, 30 layers, 24 heads)
- `wan_i2v_A14B.py`: 14B image-to-video
- `wan_t2v_A14B.py`: 14B text-to-video

Access via:
```python
from wan23.configs import WAN_CONFIGS
config = WAN_CONFIGS['ti2v_5B']
```

### Distributed Training

- FSDP for multi-GPU training with gradient checkpointing
- Sequence parallelism (Ulysses) for long sequences
- `torchrun` for multi-GPU inference

## Key Files

- `/fastvideo/sample/sample_5b.py`: Main 5B inference script
- `/webapp_single_gpu_v2.py`: Flask web server
- `/wan23/modules/model.py`: Core transformer architecture
- `/wan23/text2video.py`: WanT2V pipeline class
- `/fastvideo/distill_model.py`: Training entry point

## Environment Notes

- Python 3.10.0, CUDA 12.1, tested on A100
- Set `export TOKENIZERS_PARALLELISM=false` before running
- Use `--t5_cpu` flag to offload T5 to CPU for memory savings
- BF16 mixed precision is standard
- Sampling timesteps (4-50) trade quality for speed

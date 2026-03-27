#!/bin/bash
export TOKENIZERS_PARALLELISM=false

# ─────────────────────────────────────────
# 模式选择（取消注释其中一个）
# ─────────────────────────────────────────

# T2V 模式：只需 prompt
MODE="--T2V"
IMAGE=""

# I2V 模式：指定单张图片（取消注释下两行，注释上面两行）
# MODE=""
# IMAGE="--image ./jpg/1.png"

# ─────────────────────────────────────────
# 参数设置
# ─────────────────────────────────────────
PROMPT="A steaming cup of coffee on a wooden table by a sunny window, soft dust motes dancing in the light, cozy morning atmosphere."
OUTPUT_DIR="./test"
STEPS=50
SEED=42

# 加载 checkpoint（原始模型留空，ckpt-150/300 取消注释）
# CKPT=""
# CKPT="--resume_from_checkpoint ./outputs_5b/checkpoint-150"
CKPT="--resume_from_checkpoint ./outputs_5b/checkpoint-300"

# ─────────────────────────────────────────
mkdir -p "$OUTPUT_DIR"
torchrun --nproc_per_node 1 --master_port 29717 \
    fastvideo/sample/sample_5b.py \
    $MODE \
    $IMAGE \
    --prompt "$PROMPT" \
    --num_euler_timesteps $STEPS \
    --mixed_precision bf16 \
    --video_output_dir "$OUTPUT_DIR" \
    --seed $SEED \
    $CKPT

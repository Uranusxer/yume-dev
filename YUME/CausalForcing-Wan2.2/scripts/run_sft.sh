#!/bin/bash
# Stage 0: SFT training with per-frame action conditioning
# Default: 8 GPUs on single node. Adjust --nnodes and --rdzv_endpoint for multi-node.

set -e

export TOKENIZERS_PARALLELISM=false

# --- Config ---
CONFIG_PATH=${CONFIG_PATH:-"configs/sft_5b.yaml"}
LOGDIR=${LOGDIR:-"logs/sft_5b"}
NGPUS=${NGPUS:-8}
MASTER_PORT=${MASTER_PORT:-29500}

echo "=== Stage 0 SFT Training ==="
echo "Config: ${CONFIG_PATH}"
echo "Log dir: ${LOGDIR}"
echo "GPUs: ${NGPUS}"

torchrun \
    --nproc_per_node=${NGPUS} \
    --master_port=${MASTER_PORT} \
    train.py \
    --config_path ${CONFIG_PATH} \
    --logdir ${LOGDIR} \
    --disable-wandb \
    "$@"

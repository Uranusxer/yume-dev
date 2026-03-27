#!/bin/bash
# 全参数微调脚本 - 无需teacher模型

export TOKENIZERS_PARALLELISM=false

# GPU数量配置 (根据实际情况调整)
NUM_GPUS=${NUM_GPUS:-8}

torchrun --nproc_per_node $NUM_GPUS --master_port 29607 \
    fastvideo/distill_model.py \
    --seed 42 \
    --gradient_checkpointing \
    --train_batch_size=1 \
    --dataloader_num_workers 4 \
    --gradient_accumulation_steps=1 \
    --max_train_steps=100000 \
    --learning_rate=5e-6 \
    --mixed_precision="bf16" \
    --checkpointing_steps=100 \
    --validation_steps 100 \
    --allow_tf32 \
    --t5_cpu \
    --root_dir="./mp4_frame" \
    --full_mp4="./Sekai/" \
    --output_dir="./outputs_full"

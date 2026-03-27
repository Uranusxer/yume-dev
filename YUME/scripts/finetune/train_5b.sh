#!/bin/bash
# =============================================================================
# Yume 5B Training Script
# Based on paper configuration:
#   - Pre-trained model: Wan2.2-5B
#   - Video resolution: 704×1280
#   - Frame rate: 16 FPS
#   - Batch size: 40 (total)
#   - Optimizer: Adam with learning rate 1e-5
#   - Training iterations: 10,000 (foundation) / 600 (Self-Forcing with TSCM)
# =============================================================================

export TOKENIZERS_PARALLELISM=false
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# GPU configuration
NUM_GPUS=8
MASTER_PORT=${MASTER_PORT:-29500}

# =============================================================================
# IMPORTANT: Hardcoded paths in train_5b.py that need to be modified:
# -----------------------------------------------------------------------------
# Line 983:  ckpt_dir = "/mnt/petrelfs/maoxiaofeng/Yume_v2_release/Wan2.2-TI2V-5B"
#            -> Change to your Wan2.2-TI2V-5B checkpoint directory
#
# Line 1237: path = './InternVL3-2B-Instruct'
#            -> Ensure InternVL3-2B-Instruct is downloaded to this path
#
# Line 1211: init_steps = 21400
#            -> Set to 0 for training from scratch, or your resume step
#
# Dataset paths (default in StableVideoAnimationDataset):
#   - root_dir = "./mp4_frame"     (video clips with .mp4, .txt, .npy files)
#   - full_mp4 = "./sekai/"        (full video source directory)
# =============================================================================

# =============================================================================
# Required directories (create before running):
# -----------------------------------------------------------------------------
mkdir -p ./img1
mkdir -p ./outputs_t2v
mkdir -p ./outputs_i2v_pack_distil
mkdir -p ./outputs_5b
# =============================================================================

# Training hyperparameters from paper
# Batch size calculation: NUM_GPUS * train_batch_size * gradient_accumulation_steps = 40
# With 8 GPUs: 8 * 1 * 5 = 40
BATCH_SIZE=1
# With 8 GPUs: 8 * 1 * 5 = 40 total batch size
GRAD_ACCUM=5
LEARNING_RATE=3e-5
MAX_TRAIN_STEPS=10000  # Use 600 for Self-Forcing with TSCM stage

torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=$MASTER_PORT \
    train_5b.py \
    --model_type "wan" \
    --num_height 704 \
    --num_width 1280 \
    --num_frames 33 \
    --train_batch_size $BATCH_SIZE \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --learning_rate $LEARNING_RATE \
    --discriminator_learning_rate $LEARNING_RATE \
    --max_train_steps $MAX_TRAIN_STEPS \
    --seed 42 \
    --output_dir "./outputs_5b" \
    --checkpointing_steps 150 \
    --gradient_checkpointing \
    --allow_tf32 \
    --mixed_precision "bf16" \
    --master_weight_type "bf16" \
    --fsdp_sharding_startegy "full" \
    --sp_size 1 \
    --train_sp_batch_size 1 \
    --lr_scheduler "constant" \
    --lr_warmup_steps 100 \
    --max_grad_norm 1.0 \
    --weight_decay 0.001 \
    --ema_decay 0.95 \
    --num_euler_timesteps 100 \
    --shift 7.0 \
    --distill_cfg 3.0 \
    --dataloader_num_workers 4

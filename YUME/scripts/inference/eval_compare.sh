#!/bin/bash
# 对比测试脚本：原始 Wan2.2 vs checkpoint-150 vs checkpoint-300
# 测试 T2V（带/不带 action）和 I2V 能力
export TOKENIZERS_PARALLELISM=false

# Ensure conda yume env is active (needed when launched via nohup without conda init)
source /root/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda activate yume 2>/dev/null || true
export PATH="/root/miniconda3/envs/yume/bin:$PATH"

BASE_MODEL="/cephfs/shared/models/models--Wan-AI--Wan2.2-TI2V-5B"
CKPT_150="./outputs_5b/checkpoint-150"
CKPT_300="./outputs_5b/checkpoint-300"
STEPS=50
PORT=29717

TOTAL=18
CURRENT=0
START_TIME=$(date +%s)

print_progress() {
    local now=$(date +%s)
    local elapsed=$(( now - START_TIME ))
    local pct=$(( CURRENT * 100 / TOTAL ))
    local filled=$(( CURRENT * 30 / TOTAL ))
    local empty=$(( 30 - filled ))
    local bar=$(printf '%0.s█' $(seq 1 $filled))$(printf '%0.s░' $(seq 1 $empty))

    if [ $CURRENT -gt 0 ]; then
        local eta=$(( elapsed * (TOTAL - CURRENT) / CURRENT ))
        local eta_str=$(printf '%02d:%02d' $(( eta/60 )) $(( eta%60 )))
    else
        local eta_str="--:--"
    fi
    local elapsed_str=$(printf '%02d:%02d' $(( elapsed/60 )) $(( elapsed%60 )))

    echo ""
    echo "┌─────────────────────────────────────────────┐"
    printf  "│  进度: [%s] %3d%% (%2d/%2d)         │\n" "$bar" "$pct" "$CURRENT" "$TOTAL"
    printf  "│  已用时: %-8s  预计剩余: %-8s      │\n" "$elapsed_str" "$eta_str"
    echo    "│  当前: $1"
    printf  "│  %-44s│\n" ""
    echo    "└─────────────────────────────────────────────┘"
}

# 单次推理函数
run_inference() {
    local tag=$1
    local ckpt=$2
    local mode=$3
    local prompt=$4
    local img_dir=$5

    CURRENT=$((CURRENT + 1))
    local model_label="原始Wan2.2"
    if [ -n "$ckpt" ]; then
        model_label=$(basename "$ckpt")
    fi
    print_progress "[$mode] $model_label | $tag"

    local output_dir="./eval/${tag}"
    mkdir -p "$output_dir"

    # Skip if already has output
    if ls "$output_dir"/*.mp4 &>/dev/null; then
        print_progress "[$mode] $model_label | $tag (跳过，已存在)"
        CURRENT_STEP=$((CURRENT_STEP + 1))
        return
    fi

    local extra_args=""
    if [ -n "$ckpt" ]; then
        extra_args="--resume_from_checkpoint $ckpt"
    fi

    if [ "$mode" == "t2v" ]; then
        torchrun --nproc_per_node 1 --master_port $PORT \
            fastvideo/sample/sample_5b.py \
            --T2V \
            --prompt "$prompt" \
            --num_euler_timesteps $STEPS \
            --mixed_precision bf16 \
            --video_output_dir "$output_dir" \
            --seed 42 \
            $extra_args
    else
        torchrun --nproc_per_node 1 --master_port $PORT \
            fastvideo/sample/sample_5b.py \
            --jpg_dir "$img_dir" \
            --prompt "$prompt" \
            --rand_num_img 0.6 \
            --num_euler_timesteps $STEPS \
            --mixed_precision bf16 \
            --video_output_dir "$output_dir" \
            --seed 42 \
            $extra_args
    fi
    PORT=$((PORT + 1))
    echo "  ✓ 完成 → ./eval/${tag}/"
}

echo "=========================================="
echo "  Wan2.2 TI2V 对比推理测试"
echo "  共 $TOTAL 组，每组约 2-5 分钟"
echo "  总预计用时：~60-90 分钟"
echo "=========================================="

# ============================================================
# T2V Case 1: 无 action，纯场景描述
# ============================================================
PROMPT_T2V_SCENE="A first-person view walking through a busy city street, sunny day, pedestrians and buildings."

run_inference "orig__t2v_scene"  ""          t2v "$PROMPT_T2V_SCENE"
run_inference "ck150__t2v_scene" "$CKPT_150" t2v "$PROMPT_T2V_SCENE"
run_inference "ck300__t2v_scene" "$CKPT_300" t2v "$PROMPT_T2V_SCENE"

# ============================================================
# T2V Case 2: 带 action，向前走+镜头静止
# ============================================================
PROMPT_T2V_W="This video depicts a city walk scene with a first-person view (FPV).Person moves forward (W).Camera remains still (·)."

run_inference "orig__t2v_action_W"  ""          t2v "$PROMPT_T2V_W"
run_inference "ck150__t2v_action_W" "$CKPT_150" t2v "$PROMPT_T2V_W"
run_inference "ck300__t2v_action_W" "$CKPT_300" t2v "$PROMPT_T2V_W"

# ============================================================
# T2V Case 3: 带 action，向左移动+镜头右转
# ============================================================
PROMPT_T2V_AD="This video depicts a city walk scene with a first-person view (FPV).Person moves left (A).Camera turns right (→)."

run_inference "orig__t2v_action_AD"  ""          t2v "$PROMPT_T2V_AD"
run_inference "ck150__t2v_action_AD" "$CKPT_150" t2v "$PROMPT_T2V_AD"
run_inference "ck300__t2v_action_AD" "$CKPT_300" t2v "$PROMPT_T2V_AD"

# ============================================================
# I2V Case 1: 无 action，纯场景延伸
# ============================================================
PROMPT_I2V_SCENE="A first-person view walking through a city street, continuous smooth motion."

run_inference "orig__i2v_scene"  ""          i2v "$PROMPT_I2V_SCENE" "./jpg/"
run_inference "ck150__i2v_scene" "$CKPT_150" i2v "$PROMPT_I2V_SCENE" "./jpg/"
run_inference "ck300__i2v_scene" "$CKPT_300" i2v "$PROMPT_I2V_SCENE" "./jpg/"

# ============================================================
# I2V Case 2: 带 action，向前走
# ============================================================
PROMPT_I2V_W="This video depicts a city walk scene with a first-person view (FPV).Person moves forward (W).Camera remains still (·)."

run_inference "orig__i2v_action_W"  ""          i2v "$PROMPT_I2V_W" "./jpg/"
run_inference "ck150__i2v_action_W" "$CKPT_150" i2v "$PROMPT_I2V_W" "./jpg/"
run_inference "ck300__i2v_action_W" "$CKPT_300" i2v "$PROMPT_I2V_W" "./jpg/"

# ============================================================
# I2V Case 3: 带 action，镜头右转
# ============================================================
PROMPT_I2V_TURN="This video depicts a city walk scene with a first-person view (FPV).Person moves forward (W).Camera turns right (→)."

run_inference "orig__i2v_action_turn"  ""          i2v "$PROMPT_I2V_TURN" "./jpg/"
run_inference "ck150__i2v_action_turn" "$CKPT_150" i2v "$PROMPT_I2V_TURN" "./jpg/"
run_inference "ck300__i2v_action_turn" "$CKPT_300" i2v "$PROMPT_I2V_TURN" "./jpg/"

# 最终汇总
CURRENT=$TOTAL
print_progress "全部完成！"
echo ""
echo "=== 所有测试完成，结果保存在 ./eval/ ==="
ls ./eval/

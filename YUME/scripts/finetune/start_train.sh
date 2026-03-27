#!/bin/bash
# =============================================================================
# 后台训练启动脚本（SSH 断开后仍继续运行）
# 使用方式：bash scripts/finetune/start_train.sh
# 查看进度：tail -f logs/train_8gpu.log
# 停止训练：pkill -f train_5b.py
# =============================================================================

cd /root/YUME
mkdir -p logs

LOG_FILE="logs/train_8gpu_$(date +%Y%m%d_%H%M%S).log"

echo "启动训练，日志写入: $LOG_FILE"
echo "查看进度: tail -f $LOG_FILE"
echo "停止训练: pkill -f train_5b.py"

nohup bash scripts/finetune/train_5b.sh > "$LOG_FILE" 2>&1 &
TRAIN_PID=$!

echo "训练 PID: $TRAIN_PID"
echo $TRAIN_PID > logs/train.pid

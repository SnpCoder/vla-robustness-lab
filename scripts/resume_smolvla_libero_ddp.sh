#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"

RUN_NAME="${1:-smolvla_libero_ddp_bf16_50k}"
CKPT_STEP="${2:-010000}"
TRAIN_OUT="$PROJECT_ROOT/outputs/$RUN_NAME"
CONFIG_PATH="$TRAIN_OUT/checkpoints/$CKPT_STEP/pretrained_model/train_config.json"
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${RUN_NAME}_resume_${CKPT_STEP}.log"

LEROBOT_TRAIN_BIN="$(which lerobot-train)"

echo "=== Resuming 2xA800 DDP Training: $RUN_NAME from step $CKPT_STEP ===" | tee -a "$LOG_FILE"
echo "Config path: $CONFIG_PATH" | tee -a "$LOG_FILE"
echo "Log file:    $LOG_FILE" | tee -a "$LOG_FILE"

export CUDA_VISIBLE_DEVICES=0,1
exec torchrun --nproc-per-node=2 "$LEROBOT_TRAIN_BIN" \
  --resume=true \
  --config_path="$CONFIG_PATH" \
  --save_freq=5000 \
  >> "$LOG_FILE" 2>&1

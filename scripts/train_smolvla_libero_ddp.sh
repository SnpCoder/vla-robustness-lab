#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"

RUN_NAME="${1:-smolvla_libero_ddp_bf16_50k}"
TRAIN_OUT="$PROJECT_ROOT/outputs/$RUN_NAME"
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"

LEROBOT_TRAIN_BIN="$(which lerobot-train)"
LOG_FILE="$LOG_DIR/${RUN_NAME}.log"

echo "=== Launching 2xA800 DDP Training: $RUN_NAME ==="
echo "Output dir: $TRAIN_OUT"
echo "Log file:   $LOG_FILE"

CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc-per-node=2 "$LEROBOT_TRAIN_BIN" \
  --policy.type=smolvla \
  --policy.load_vlm_weights=true \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=1.5e-4 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=50000 \
  --dataset.repo_id=lerobot/libero \
  --dataset.video_backend=torchcodec \
  --accelerator.mixed_precision=bf16 \
  --output_dir="$TRAIN_OUT" \
  --job_name="$RUN_NAME" \
  --seed=42 \
  --steps=50000 \
  --batch_size=64 \
  --num_workers=8 \
  --log_freq=200 \
  --save_freq=10000 \
  --trackio.enable=false \
  2>&1 | tee "$LOG_FILE"

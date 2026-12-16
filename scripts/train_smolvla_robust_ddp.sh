#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"

RUN_NAME="${1:-smolvla_libero_robust_v1_20k}"
INIT_POLICY="${2:-$PROJECT_ROOT/outputs/smolvla_libero_ddp_bf16_50k/checkpoints/050000/pretrained_model}"
AUG_CFG="${3:-$PROJECT_ROOT/configs/robust_aug_v1.json}"

TRAIN_OUT="$PROJECT_ROOT/outputs/$RUN_NAME"
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${RUN_NAME}.log"

export ROBUST_AUG_CONFIG="$AUG_CFG"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1

echo "=== Launching 2xA800 Robust Post-Training: $RUN_NAME ===" | tee "$LOG_FILE"
echo "Init policy: $INIT_POLICY" | tee -a "$LOG_FILE"
echo "Aug config:  $AUG_CFG" | tee -a "$LOG_FILE"
echo "Output dir:  $TRAIN_OUT" | tee -a "$LOG_FILE"

exec torchrun --nproc-per-node=2 "$PROJECT_ROOT/src/robust_vla/train_robust.py" \
  --policy.path="$INIT_POLICY" \
  --policy.push_to_hub=false \
  --policy.optimizer_lr=8e-5 \
  --policy.scheduler_warmup_steps=500 \
  --policy.scheduler_decay_steps=20000 \
  --dataset.repo_id=lerobot/libero \
  --dataset.video_backend=torchcodec \
  --accelerator.mixed_precision=bf16 \
  --output_dir="$TRAIN_OUT" \
  --job_name="$RUN_NAME" \
  --seed=42 \
  --steps=20000 \
  --batch_size=64 \
  --num_workers=8 \
  --log_freq=200 \
  --save_freq=2500 \
  --trackio.enable=false \
  >> "$LOG_FILE" 2>&1

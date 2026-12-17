#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"

RUN_NAME="${1:-smolvla_libero_robust_v2_fast_10k}"
INIT_POLICY="${2:-$PROJECT_ROOT/outputs/smolvla_libero_robust_v1_20k/checkpoints/020000/pretrained_model}"
AUG_CFG="${3:-$PROJECT_ROOT/configs/robust_aug_v2.json}"
STEPS="${4:-10000}"
BATCH_SIZE="${5:-64}"
SAVE_FREQ="${6:-2500}"
LR="${7:-4.5e-5}"
WARMUP="${8:-400}"

TRAIN_OUT="$PROJECT_ROOT/outputs/$RUN_NAME"
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${RUN_NAME}.log"

export ROBUST_AUG_CONFIG="$AUG_CFG"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1

echo "=== Launching 2xA800 V2-Fast Robust Post-Training: $RUN_NAME ===" | tee "$LOG_FILE"
echo "Init policy: $INIT_POLICY" | tee -a "$LOG_FILE"
echo "Aug config:  $AUG_CFG" | tee -a "$LOG_FILE"
echo "Steps:       $STEPS, BatchSize/GPU: $BATCH_SIZE, LR: $LR, Warmup: $WARMUP" | tee -a "$LOG_FILE"
echo "Output dir:  $TRAIN_OUT" | tee -a "$LOG_FILE"

exec torchrun --nproc-per-node=2 "$PROJECT_ROOT/src/robust_vla/train_robust.py" \
  --policy.path="$INIT_POLICY" \
  --policy.push_to_hub=false \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.tokenizer_max_length=128 \
  --policy.optimizer_lr="$LR" \
  --policy.scheduler_warmup_steps="$WARMUP" \
  --policy.scheduler_decay_steps="$STEPS" \
  --dataset.repo_id=lerobot/libero \
  --dataset.video_backend=torchcodec \
  --accelerator.mixed_precision=bf16 \
  --output_dir="$TRAIN_OUT" \
  --job_name="$RUN_NAME" \
  --seed=42 \
  --steps="$STEPS" \
  --batch_size="$BATCH_SIZE" \
  --num_workers=12 \
  --log_freq=200 \
  --save_freq="$SAVE_FREQ" \
  --trackio.enable=false \
  >> "$LOG_FILE" 2>&1

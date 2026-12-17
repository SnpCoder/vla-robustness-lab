#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"

RUN_NAME="${1:-smolvla_libero_robust_v2_data_8k}"
INIT_POLICY="${2:-$PROJECT_ROOT/outputs/smolvla_libero_robust_v2_fast_10k/checkpoints/010000/pretrained_model}"
AUG_CFG="${3:-$PROJECT_ROOT/configs/robust_aug_v2_data.json}"
MERGED_ROOT="${4:-$PROJECT_ROOT/outputs/datasets/libero_v2_merged}"
STEPS="${5:-8000}"
BATCH_SIZE="${6:-64}"
SAVE_FREQ="${7:-2000}"
LR="${8:-3.0e-5}"
WARMUP="${9:-300}"

TRAIN_OUT="$PROJECT_ROOT/outputs/$RUN_NAME"
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${RUN_NAME}.log"

export ROBUST_AUG_CONFIG="$AUG_CFG"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=0,1

echo "=== Launching 2xA800 V2-Data Robust Post-Training: $RUN_NAME ===" | tee "$LOG_FILE"
echo "Init policy:  $INIT_POLICY" | tee -a "$LOG_FILE"
echo "Dataset root: $MERGED_ROOT" | tee -a "$LOG_FILE"
echo "Aug config:   $AUG_CFG" | tee -a "$LOG_FILE"

exec torchrun --nproc-per-node=2 "$PROJECT_ROOT/src/robust_vla/train_robust.py" \
  --policy.path="$INIT_POLICY" \
  --policy.push_to_hub=false \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --policy.tokenizer_max_length=128 \
  --policy.optimizer_lr="$LR" \
  --policy.scheduler_warmup_steps="$WARMUP" \
  --policy.scheduler_decay_steps="$STEPS" \
  --dataset.repo_id=local/libero_v2_merged \
  --dataset.root="$MERGED_ROOT" \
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

#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"

POLICY_PATH="${1:?Usage: $0 <policy_path> <tasks_csv> <eval_name> <gpu_id> [n_episodes] [extra_args...]}"
TASKS_CSV="${2:?Usage: $0 <policy_path> <tasks_csv> <eval_name> <gpu_id> [n_episodes] [extra_args...]}"
EVAL_NAME="${3:?Usage: $0 <policy_path> <tasks_csv> <eval_name> <gpu_id> [n_episodes] [extra_args...]}"
GPU_ID="${4:?Usage: $0 <policy_path> <tasks_csv> <eval_name> <gpu_id> [n_episodes] [extra_args...]}"
N_EPISODES="${5:-10}"
shift 5 || true

EVAL_OUT="$PROJECT_ROOT/outputs/$EVAL_NAME"
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"
rm -rf "$EVAL_OUT"
LOG_FILE="$LOG_DIR/${EVAL_NAME}.log"

echo "=== LIBERO Eval: $EVAL_NAME ===" | tee "$LOG_FILE"
echo "Policy:     $POLICY_PATH" | tee -a "$LOG_FILE"
echo "Tasks:      $TASKS_CSV" | tee -a "$LOG_FILE"
echo "Episodes:   $N_EPISODES / task, GPU: $GPU_ID" | tee -a "$LOG_FILE"
echo "Extra args: $*" | tee -a "$LOG_FILE"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MUJOCO_EGL_DEVICE_ID="$GPU_ID"

exec lerobot-eval \
  --policy.path="$POLICY_PATH" \
  --env.type=libero \
  --env.task="$TASKS_CSV" \
  --env.init_states=true \
  --env.hard_reset=true \
  --env.max_parallel_tasks=1 \
  --eval.batch_size=1 \
  --eval.n_episodes="$N_EPISODES" \
  --seed=42 \
  --output_dir="$EVAL_OUT" \
  "$@" \
  >> "$LOG_FILE" 2>&1

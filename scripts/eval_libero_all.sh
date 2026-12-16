#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"

POLICY_PATH="${1:?Usage: $0 <policy_path_or_hf_repo> <eval_name> [n_episodes] [gpu_id]}"
EVAL_NAME="${2:?Usage: $0 <policy_path_or_hf_repo> <eval_name> [n_episodes] [gpu_id]}"
N_EPISODES="${3:-10}"
GPU_ID="${4:-0}"

EVAL_OUT="$PROJECT_ROOT/outputs/eval_${EVAL_NAME}"
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/eval_${EVAL_NAME}.log"

echo "=== Evaluating Policy on LIBERO 4 Suites ==="
echo "Policy:     $POLICY_PATH"
echo "Output dir: $EVAL_OUT"
echo "Episodes:   $N_EPISODES per task (40 tasks total)"
echo "GPU:        $GPU_ID"

CUDA_VISIBLE_DEVICES="$GPU_ID" MUJOCO_EGL_DEVICE_ID="$GPU_ID" lerobot-eval \
  --policy.path="$POLICY_PATH" \
  --env.type=libero \
  --env.task=libero_spatial,libero_object,libero_goal,libero_10 \
  --env.init_states=true \
  --env.hard_reset=true \
  --env.max_parallel_tasks=1 \
  --eval.batch_size=1 \
  --eval.n_episodes="$N_EPISODES" \
  --seed=42 \
  --output_dir="$EVAL_OUT" \
  2>&1 | tee "$LOG_FILE"

#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env_libero_plus.sh"

POLICY_PATH="${1:?Usage: $0 <policy_path> <suite> <manifest_json> <eval_name> <gpu_id> [extra_args...]}"
SUITE="${2:?Usage: $0 <policy_path> <suite> <manifest_json> <eval_name> <gpu_id> [extra_args...]}"
MANIFEST="${3:?Usage: $0 <policy_path> <suite> <manifest_json> <eval_name> <gpu_id> [extra_args...]}"
EVAL_NAME="${4:?Usage: $0 <policy_path> <suite> <manifest_json> <eval_name> <gpu_id> [extra_args...]}"
GPU_ID="${5:?Usage: $0 <policy_path> <suite> <manifest_json> <eval_name> <gpu_id> [extra_args...]}"
shift 5 || true

TASK_IDS=$(python -c "import json,sys; m=json.load(open(sys.argv[1])); print(json.dumps(m['suites'][sys.argv[2]]['task_ids']))" "$MANIFEST" "$SUITE")

EVAL_OUT="$PROJECT_ROOT/outputs/$EVAL_NAME"
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"
rm -rf "$EVAL_OUT"
LOG_FILE="$LOG_DIR/${EVAL_NAME}.log"

echo "=== LIBERO-plus OOD Eval: $EVAL_NAME ===" | tee "$LOG_FILE"
echo "Policy:     $POLICY_PATH" | tee -a "$LOG_FILE"
echo "Suite:      $SUITE" | tee -a "$LOG_FILE"
echo "Manifest:   $MANIFEST" | tee -a "$LOG_FILE"
echo "GPU:        $GPU_ID" | tee -a "$LOG_FILE"
echo "Extra args: $*" | tee -a "$LOG_FILE"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MUJOCO_EGL_DEVICE_ID="$GPU_ID"

exec lerobot-eval \
  --policy.path="$POLICY_PATH" \
  --env.type=libero_plus \
  --env.task="$SUITE" \
  --env.task_ids="$TASK_IDS" \
  --env.init_states=true \
  --env.hard_reset=true \
  --env.max_parallel_tasks=1 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --seed=42 \
  --output_dir="$EVAL_OUT" \
  "$@" \
  >> "$LOG_FILE" 2>&1

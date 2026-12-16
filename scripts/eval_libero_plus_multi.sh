#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
POLICY_PATH="${1:?Usage: $0 <policy_path> <manifest_json> <run_prefix> <gpu_id> <suites_comma> [extra_args...]}"
MANIFEST="${2:?}"
RUN_PREFIX="${3:?}"
GPU_ID="${4:?}"
SUITES_COMMA="${5:?}"
shift 5 || true

IFS=',' read -ra SUITES <<< "$SUITES_COMMA"
for SUITE in "${SUITES[@]}"; do
  echo ">>> Running LIBERO-plus suite=$SUITE on GPU $GPU_ID"
  bash "$PROJECT_ROOT/scripts/eval_libero_plus_suite.sh" \
    "$POLICY_PATH" \
    "$SUITE" \
    "$MANIFEST" \
    "${RUN_PREFIX}_${SUITE}" \
    "$GPU_ID" \
    "$@"
done
echo "=== Completed suites: $SUITES_COMMA on GPU $GPU_ID ==="

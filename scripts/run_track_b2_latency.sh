#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

POLICY_PATH="${1:-$PROJECT_ROOT/outputs/smolvla_libero_ddp_bf16_50k/checkpoints/050000/pretrained_model}"
OUT_DIR="${2:-$PROJECT_ROOT/outputs/reports/track_b_latency}"
GPU_ID="${3:-1}"

mkdir -p "$OUT_DIR" "$PROJECT_ROOT/outputs/logs"
LOG_FILE="$PROJECT_ROOT/outputs/logs/track_b2_latency.log"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MUJOCO_EGL_DEVICE_ID="$GPU_ID"

{
  echo "=== Track B2: Closed-Loop Latency Stress Test (GPU $GPU_ID) ==="
  for LAT in 1 2 4; do
    for MODE in sync_stall async_skip async_ensemble; do
      python "$PROJECT_ROOT/src/robust_vla/latency_bench.py" \
        --policy-path "$POLICY_PATH" --num-steps 5 --bf16 --mode "$MODE" --latency-steps "$LAT" \
        --out-json "$OUT_DIR/b2_lat${LAT}_${MODE}.json"
    done
  done
  echo "=== Track B2 complete! ==="
} > "$LOG_FILE" 2>&1

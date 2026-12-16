#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

POLICY_PATH="${1:-$PROJECT_ROOT/outputs/smolvla_libero_ddp_bf16_50k/checkpoints/050000/pretrained_model}"
OUT_DIR="${2:-$PROJECT_ROOT/outputs/reports/track_b_latency}"
GPU_ID="${3:-0}"

mkdir -p "$OUT_DIR" "$PROJECT_ROOT/outputs/logs"
LOG_FILE="$PROJECT_ROOT/outputs/logs/track_b1_pareto.log"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MUJOCO_EGL_DEVICE_ID="$GPU_ID"

{
  echo "=== Track B1: Flow-Matching Denoising-Step & BF16 Pareto Sweep (GPU $GPU_ID) ==="
  python "$PROJECT_ROOT/src/robust_vla/latency_bench.py" \
    --policy-path "$POLICY_PATH" --num-steps 10 --mode sync_stall --latency-steps 0 \
    --out-json "$OUT_DIR/b1_steps10_fp32.json"

  for STEPS in 10 5 2 1; do
    python "$PROJECT_ROOT/src/robust_vla/latency_bench.py" \
      --policy-path "$POLICY_PATH" --num-steps "$STEPS" --bf16 --mode sync_stall --latency-steps 0 \
      --out-json "$OUT_DIR/b1_steps${STEPS}_bf16.json"
  done
  echo "=== Track B1 complete! ==="
} > "$LOG_FILE" 2>&1

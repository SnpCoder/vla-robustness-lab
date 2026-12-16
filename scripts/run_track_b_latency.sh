#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"

POLICY_PATH="${1:-$PROJECT_ROOT/outputs/smolvla_libero_ddp_bf16_50k/checkpoints/050000/pretrained_model}"
OUT_DIR="${2:-$PROJECT_ROOT/outputs/reports/track_b_latency}"
GPU_ID="${3:-0}"

mkdir -p "$OUT_DIR"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MUJOCO_EGL_DEVICE_ID="$GPU_ID"

echo "=== Track B1: Flow-Matching Denoising-Step & BF16 Pareto Sweep (80 eps each) ==="
# 4 suites x 5 tasks x 4 eps = 80 episodes per setting
python "$PROJECT_ROOT/src/robust_vla/latency_bench.py" \
  --policy-path "$POLICY_PATH" --num-steps 10 --mode sync_stall --latency-steps 0 \
  --out-json "$OUT_DIR/b1_steps10_fp32.json"

for STEPS in 10 5 2 1; do
  python "$PROJECT_ROOT/src/robust_vla/latency_bench.py" \
    --policy-path "$POLICY_PATH" --num-steps "$STEPS" --bf16 --mode sync_stall --latency-steps 0 \
    --out-json "$OUT_DIR/b1_steps${STEPS}_bf16.json"
done

echo "=== Track B2: Closed-Loop Latency Stress Test (0 / 50 / 100 / 200 ms @ 20Hz) ==="
for LAT in 1 2 4; do
  for MODE in sync_stall async_skip async_ensemble; do
    python "$PROJECT_ROOT/src/robust_vla/latency_bench.py" \
      --policy-path "$POLICY_PATH" --num-steps 5 --bf16 --mode "$MODE" --latency-steps "$LAT" \
      --out-json "$OUT_DIR/b2_lat${LAT}_${MODE}.json"
  done
done

echo "=== Track B complete! Results in $OUT_DIR ==="

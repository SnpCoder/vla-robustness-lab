#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"
export PYTHONPATH="$PROJECT_ROOT/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

MODE="${1:-all}"
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"

DS_ROOT="$PROJECT_ROOT/outputs/datasets"
S_SPATIAL_A="$DS_ROOT/libero_3d_shard_spatial_a"
S_SPATIAL_B="$DS_ROOT/libero_3d_shard_spatial_b"
S_OBJECT_A="$DS_ROOT/libero_3d_shard_object_a"
S_OBJECT_B="$DS_ROOT/libero_3d_shard_object_b"
S_GOAL_A="$DS_ROOT/libero_3d_shard_goal_a"
S_GOAL_B="$DS_ROOT/libero_3d_shard_goal_b"
S_10_A="$DS_ROOT/libero_3d_shard_10_a"
S_10_B="$DS_ROOT/libero_3d_shard_10_b"
MERGED="$DS_ROOT/libero_v2_merged"

run_gpu1() {
  echo "=== [GPU 1] Launching 3 parallel 3D distillation workers (~62GB peak / ~33GB steady) ==="
  CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1 OMP_NUM_THREADS=8 python "$PROJECT_ROOT/src/robust_vla/gen_3d_distill_dataset.py" \
    --suites libero_spatial --task-ids 0 1 2 3 4 5 6 7 --n-multiview-per-task 12 --n-initstate-per-task 12 \
    --repo-id local/libero_3d_spatial_a --out-dir "$S_SPATIAL_A" --seed 100 --verify-cam-align \
    > "$LOG_DIR/gen_3d_spatial_a.log" 2>&1 &
  local P0=$!

  CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1 OMP_NUM_THREADS=8 python "$PROJECT_ROOT/src/robust_vla/gen_3d_distill_dataset.py" \
    --suites libero_object --task-ids 0 1 2 3 4 5 6 7 --n-multiview-per-task 12 --n-initstate-per-task 12 \
    --repo-id local/libero_3d_object_a --out-dir "$S_OBJECT_A" --seed 200 \
    > "$LOG_DIR/gen_3d_object_a.log" 2>&1 &
  local P1=$!

  CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1 OMP_NUM_THREADS=8 python "$PROJECT_ROOT/src/robust_vla/gen_3d_distill_dataset.py" \
    --suites libero_10 --task-ids 0 1 2 3 4 --n-multiview-per-task 12 --n-initstate-per-task 12 \
    --repo-id local/libero_3d_10_a --out-dir "$S_10_A" --seed 300 \
    > "$LOG_DIR/gen_3d_10_a.log" 2>&1 &
  local P2=$!

  local FAIL=0
  for p in "$P0" "$P1" "$P2"; do
    if ! wait "$p"; then
      FAIL=1
    fi
  done
  if [[ "$FAIL" -ne 0 ]]; then
    echo "ERROR: GPU 1 3D dataset worker failed!"
    exit 1
  fi
  echo "=== [GPU 1] All 3 3D dataset workers finished cleanly ==="
}

run_gpu0() {
  echo "=== [GPU 0] Launching 3 parallel 3D distillation workers (~62GB peak / ~33GB steady) ==="
  CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 OMP_NUM_THREADS=8 python "$PROJECT_ROOT/src/robust_vla/gen_3d_distill_dataset.py" \
    --suites libero_goal --task-ids 0 1 2 3 4 5 6 --n-multiview-per-task 12 --n-initstate-per-task 12 \
    --repo-id local/libero_3d_goal_a --out-dir "$S_GOAL_A" --seed 400 \
    > "$LOG_DIR/gen_3d_goal_a.log" 2>&1 &
  local P0=$!

  CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 OMP_NUM_THREADS=8 python "$PROJECT_ROOT/src/robust_vla/gen_3d_distill_dataset.py" \
    --suites libero_10 --task-ids 5 6 7 8 9 --n-multiview-per-task 12 --n-initstate-per-task 12 \
    --repo-id local/libero_3d_10_b --out-dir "$S_10_B" --seed 500 \
    > "$LOG_DIR/gen_3d_10_b.log" 2>&1 &
  local P1=$!

  (
    export CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 OMP_NUM_THREADS=8
    python "$PROJECT_ROOT/src/robust_vla/gen_3d_distill_dataset.py" \
      --suites libero_spatial --task-ids 8 9 --n-multiview-per-task 12 --n-initstate-per-task 12 \
      --repo-id local/libero_3d_spatial_b --out-dir "$S_SPATIAL_B" --seed 600
    python "$PROJECT_ROOT/src/robust_vla/gen_3d_distill_dataset.py" \
      --suites libero_object --task-ids 8 9 --n-multiview-per-task 12 --n-initstate-per-task 12 \
      --repo-id local/libero_3d_object_b --out-dir "$S_OBJECT_B" --seed 700
    python "$PROJECT_ROOT/src/robust_vla/gen_3d_distill_dataset.py" \
      --suites libero_goal --task-ids 7 8 9 --n-multiview-per-task 12 --n-initstate-per-task 12 \
      --repo-id local/libero_3d_goal_b --out-dir "$S_GOAL_B" --seed 800
  ) > "$LOG_DIR/gen_3d_tail.log" 2>&1 &
  local P2=$!

  local FAIL=0
  for p in "$P0" "$P1" "$P2"; do
    if ! wait "$p"; then
      FAIL=1
    fi
  done
  if [[ "$FAIL" -ne 0 ]]; then
    echo "ERROR: GPU 0 3D dataset worker failed!"
    exit 1
  fi
  echo "=== [GPU 0] All 3 3D dataset workers finished cleanly ==="
}

run_merge() {
  echo "=== Merging all 8 3D dataset shards with lerobot/libero ==="
  python "$PROJECT_ROOT/scripts/merge_libero_3d_dataset.py" \
    --shard-dirs "$S_SPATIAL_A" "$S_SPATIAL_B" "$S_OBJECT_A" "$S_OBJECT_B" "$S_GOAL_A" "$S_GOAL_B" "$S_10_A" "$S_10_B" \
    --out-dir "$MERGED" \
    --output-repo-id local/libero_v2_merged \
    2>&1 | tee "$LOG_DIR/merge_libero_3d.log"
}

case "$MODE" in
  gpu1)
    run_gpu1
    ;;
  gpu0)
    run_gpu0
    ;;
  merge)
    run_merge
    ;;
  all)
    run_gpu1 &
    local_p1=$!
    run_gpu0 &
    local_p0=$!
    wait "$local_p1"
    wait "$local_p0"
    run_merge
    ;;
  *)
    echo "Usage: $0 [gpu1|gpu0|merge|all]"
    exit 1
    ;;
esac

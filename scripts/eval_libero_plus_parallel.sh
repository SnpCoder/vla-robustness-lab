#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env_libero_plus.sh"

POLICY_PATH="${1:?Usage: $0 <policy_path> <manifest_json> <run_prefix> <workers_per_gpu> [extra_args...]}"
MANIFEST="${2:?}"
RUN_PREFIX="${3:?}"
WORKERS_PER_GPU="${4:?}"
shift 4 || true
EXTRA_ARGS=("$@")

GPU_IDS="${GPU_IDS:-0 1}"
SUITES_FILTER="${SUITES_FILTER:-libero_spatial libero_object libero_goal libero_10}"
read -r -a GPU_ARR <<< "$GPU_IDS"
N_GPUS=${#GPU_ARR[@]}
N_WORKERS=$((N_GPUS * WORKERS_PER_GPU))
THREADS=$((80 / N_WORKERS))
if (( THREADS < 2 )); then
  THREADS=2
elif (( THREADS > 8 )); then
  THREADS=8
fi
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"

echo "=== Parallel LIBERO-plus OOD Eval: $RUN_PREFIX ==="
echo "Policy:          $POLICY_PATH"
echo "Manifest:        $MANIFEST"
echo "GPUs:            ${GPU_ARR[*]} | Workers: $N_WORKERS ($WORKERS_PER_GPU per GPU, OMP=$THREADS)"
echo "Suites:          $SUITES_FILTER"
echo "Extra args:      ${EXTRA_ARGS[*]:-<none>}"

# Compute per-worker (suite, task_ids_json) plan using python
PLAN_FILE="/tmp/${RUN_PREFIX}_plan.tsv"
python - "$MANIFEST" "$N_WORKERS" "$SUITES_FILTER" "$GPU_IDS" > "$PLAN_FILE" <<'PY'
import json, sys

manifest = json.load(open(sys.argv[1]))
n_workers = int(sys.argv[2])
suites = sys.argv[3].split()
gpu_ids = sys.argv[4].split()

for w in range(n_workers):
    gpu = gpu_ids[w % len(gpu_ids)]
    for suite in suites:
        tids = manifest["suites"][suite]["task_ids"]
        # Strided slice so difficulty levels & categories are balanced across workers
        shard = tids[w::n_workers]
        if shard:
            print(f"{w}\t{gpu}\t{suite}\t{json.dumps(shard)}")
PY

PIDS=()
for ((w=0; w<N_WORKERS; w++)); do
  GPU="${GPU_ARR[$((w % N_GPUS))]}"
  W_LOG="$LOG_DIR/${RUN_PREFIX}_w${w}.log"
  (
    export CUDA_VISIBLE_DEVICES="$GPU"
    export MUJOCO_EGL_DEVICE_ID="$GPU"
    export OMP_NUM_THREADS="$THREADS"
    export MKL_NUM_THREADS="$THREADS"

    while IFS=$'\t' read -r wid _ suite tids_json; do
      if [[ "$wid" != "$w" ]]; then
        continue
      fi
      OUT_DIR="$PROJECT_ROOT/outputs/${RUN_PREFIX}_w${w}_${suite}"
      rm -rf "$OUT_DIR"
      echo "[worker=$w gpu=$GPU] Starting $suite ($(echo "$tids_json" | tr -cd ',' | wc -c | awk '{print $1+1}') tasks)"
      lerobot-eval \
        --policy.path="$POLICY_PATH" \
        --env.type=libero_plus \
        --env.task="$suite" \
        --env.task_ids="$tids_json" \
        --env.init_states=true \
        --env.hard_reset=true \
        --env.max_parallel_tasks=1 \
        --eval.batch_size=1 \
        --eval.n_episodes=1 \
        --seed=42 \
        --output_dir="$OUT_DIR" \
        "${EXTRA_ARGS[@]}"
    done < "$PLAN_FILE"
  ) > "$W_LOG" 2>&1 &
  PIDS+=($!)
done

FAIL=0
for idx in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$idx]}"; then
    echo "ERROR: Worker $idx failed! Check $LOG_DIR/${RUN_PREFIX}_w${idx}.log"
    FAIL=1
  fi
done
rm -f "$PLAN_FILE"

if [[ "$FAIL" -ne 0 ]]; then
  exit 1
fi

echo "=== All $N_WORKERS workers completed for $RUN_PREFIX ==="

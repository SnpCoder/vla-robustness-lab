#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"

POLICY_PATH="${1:?Usage: $0 <policy_path> <run_prefix> <workers_per_gpu> [n_episodes=10] [extra_args...]}"
RUN_PREFIX="${2:?}"
WORKERS_PER_GPU="${3:?}"
N_EPISODES="${4:-10}"
shift 4 || true
EXTRA_ARGS=("$@")

N_WORKERS=$((2 * WORKERS_PER_GPU))
THREADS=$((80 / N_WORKERS))
if (( THREADS < 2 )); then
  THREADS=2
elif (( THREADS > 8 )); then
  THREADS=8
fi
LOG_DIR="$PROJECT_ROOT/outputs/logs"
mkdir -p "$LOG_DIR"

echo "=== Parallel LIBERO 4-Suite Eval: $RUN_PREFIX ==="
echo "Policy:          $POLICY_PATH"
echo "Workers:         $N_WORKERS ($WORKERS_PER_GPU per GPU x 2 GPUs, OMP=$THREADS)"
echo "Episodes/task:   $N_EPISODES (40 tasks total)"
echo "Extra args:      ${EXTRA_ARGS[*]:-<none>}"

PLAN_FILE="/tmp/${RUN_PREFIX}_plan.tsv"
python - "$N_WORKERS" > "$PLAN_FILE" <<'PY'
import json, sys

n_workers = int(sys.argv[1])
suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
all_pairs = [(s, tid) for s in suites for tid in range(10)]

# Distribute the 40 (suite, tid) pairs across workers and group by suite per worker
for w in range(n_workers):
    gpu = w % 2
    mine = all_pairs[w::n_workers]
    by_suite = {}
    for s, tid in mine:
        by_suite.setdefault(s, []).append(tid)
    for s, tids in by_suite.items():
        print(f"{w}\t{gpu}\t{s}\t{json.dumps(tids)}")
PY

PIDS=()
for ((w=0; w<N_WORKERS; w++)); do
  GPU=$((w % 2))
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
      echo "[worker=$w gpu=$GPU] Starting $suite task_ids=$tids_json"
      lerobot-eval \
        --policy.path="$POLICY_PATH" \
        --env.type=libero \
        --env.task="$suite" \
        --env.task_ids="$tids_json" \
        --env.init_states=true \
        --env.hard_reset=true \
        --env.max_parallel_tasks=1 \
        --eval.batch_size=1 \
        --eval.n_episodes="$N_EPISODES" \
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

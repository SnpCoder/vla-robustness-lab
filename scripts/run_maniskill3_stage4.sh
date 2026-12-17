#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
MS_OUT="$PROJECT_ROOT/outputs/maniskill3"
mkdir -p "$MS_OUT" "$PROJECT_ROOT/outputs/logs"

echo "=== [1/4] GPU-Parallel Scaling Benchmark (num_envs=64..1024, state & rgb) ==="
source "$PROJECT_ROOT/scripts/env_maniskill3.sh"
CUDA_VISIBLE_DEVICES=0 python "$PROJECT_ROOT/maniskill3_gpu/bench_throughput.py" \
  --env-id PickCube-v1 --gpu-id 0 --out-json "$MS_OUT/scaling_bench.json"

echo "=== [2/4] GPU-Parallel State PPO Teacher (1024 parallel envs on A800) ==="
CUDA_VISIBLE_DEVICES=0 python "$PROJECT_ROOT/maniskill3_gpu/train_state_ppo.py" \
  --env-id PickCube-v1 --num-envs 1024 --total-timesteps 6000000 \
  --out-dir "$MS_OUT/ppo_pickcube_state"

echo "=== [3/4] GPU-Parallel Visual+Proprio Distillation Rollout (64 envs, 128x128 RGB) ==="
PYTHONPATH="$PROJECT_ROOT/maniskill3_gpu" CUDA_VISIBLE_DEVICES=0 python "$PROJECT_ROOT/maniskill3_gpu/export_to_lerobot.py" \
  --ckpt "$MS_OUT/ppo_pickcube_state/state_ppo_agent.pt" \
  --num-envs 64 --target-episodes 120 --img-size 128 --out-dir "$MS_OUT/npz_episodes"

echo "=== [4/4] Convert to LeRobotDataset v3.0 ==="
source "$PROJECT_ROOT/scripts/env.sh"
python "$PROJECT_ROOT/maniskill3_gpu/convert_to_lerobot_v3.py" \
  --npz-dir "$MS_OUT/npz_episodes" \
  --out-dir "$PROJECT_ROOT/outputs/datasets/maniskill3_pickcube_lerobot"

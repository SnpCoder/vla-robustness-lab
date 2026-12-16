#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab"
source "$PROJECT_ROOT/scripts/env.sh"

TRAIN_OUT="$PROJECT_ROOT/outputs/smoke_smolvla_libero"
EVAL_OUT="$PROJECT_ROOT/outputs/eval_smoke_smolvla"
rm -rf "$TRAIN_OUT" "$EVAL_OUT"

echo "=== [1/2] SmolVLA 50-step smoke training on lerobot/libero ==="
CUDA_VISIBLE_DEVICES=0 lerobot-train \
  --policy.type=smolvla \
  --policy.load_vlm_weights=true \
  --policy.push_to_hub=false \
  --dataset.repo_id=lerobot/libero \
  --dataset.video_backend=torchcodec \
  --output_dir="$TRAIN_OUT" \
  --job_name=smoke_smolvla_libero \
  --steps=50 \
  --batch_size=16 \
  --num_workers=8 \
  --log_freq=10 \
  --save_freq=50 \
  --trackio.enable=false

echo "=== [2/2] LIBERO closed-loop smoke evaluation ==="
CUDA_VISIBLE_DEVICES=0 lerobot-eval \
  --policy.path="$TRAIN_OUT/checkpoints/000050/pretrained_model" \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids='[0]' \
  --eval.batch_size=1 \
  --eval.n_episodes=2 \
  --output_dir="$EVAL_OUT"

echo "=== Smoke test finished! Generated videos: ==="
find "$EVAL_OUT" -name "*.mp4" -ls

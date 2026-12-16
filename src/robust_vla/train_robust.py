#!/usr/bin/env python3
"""Non-invasive LeRobot training launcher with online 4-axis robustness augmentations.

Hooks `lerobot.scripts.lerobot_train._preprocess_dataset_batch` strictly during training so:
  - Upstream `lerobot/` stays completely untouched.
  - Saved checkpoints keep standard `policy_preprocessor.json` and work natively with `lerobot-eval`.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Ensure `vla-robustness-lab/src` is importable
SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import torch
import lerobot.scripts.lerobot_train as lt

from robust_vla.augmentations import MultiAxisRobustAugmenter, RobustAugConfig


def main() -> None:
    aug_cfg_path = os.environ.get("ROBUST_AUG_CONFIG")
    if not aug_cfg_path:
        raise RuntimeError("ROBUST_AUG_CONFIG environment variable must point to a JSON config.")

    cfg = RobustAugConfig.from_json(aug_cfg_path)
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    aug_device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    augmenter = MultiAxisRobustAugmenter(cfg, seed=42 + rank * 1009, device=aug_device)

    orig_preprocess = lt._preprocess_dataset_batch

    def _robust_preprocess(batch, camera_keys, rename_map, preprocessor):
        for cam_key in camera_keys:
            if cam_key in batch and batch[cam_key].dtype == torch.uint8:
                batch[cam_key] = batch[cam_key].to(dtype=torch.float32) / 255.0
        batch = augmenter(batch)
        return orig_preprocess(batch, camera_keys, rename_map, preprocessor)

    lt._preprocess_dataset_batch = _robust_preprocess

    if rank == 0:
        logging.info(
            "[robust_vla] Active 4-axis robustness augmenter from %s (clean_prob=%.2f, "
            "sensor=%.2f, viewpoint=%.2f, paraphrase=%.2f, state_noise=%.2f, pose_drop=%.2f)",
            aug_cfg_path,
            cfg.clean_sample_prob,
            cfg.sensor_noise_prob,
            cfg.viewpoint_main_prob,
            cfg.paraphrase_prob,
            cfg.state_noise_prob,
            cfg.state_pose_dropout_prob,
        )

    lt.main()


if __name__ == "__main__":
    main()

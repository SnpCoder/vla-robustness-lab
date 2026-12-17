#!/usr/bin/env python3
"""Non-invasive LeRobot training launcher with online 4-axis robustness augmentations (V1 + V2).

Hooks:
  1. `lerobot_train._preprocess_dataset_batch` (strictly during training) for 4-axis online augmentations.
  2. `lerobot_train.make_pre_post_processors` (optional V2 upgrades) to:
     - Raise `TokenizerProcessorStep.max_length` (e.g. 48 -> 128) cleanly in both runtime & saved JSON.
     - Optionally zero absolute 6D EEF pose dims [0:6] inside `NormalizerProcessorStep`
       (mean[:6]=0, std[:6]=1e6) so BOTH training and vanilla `lerobot-eval` stay immune to OOD initial poses
       while keeping exact 2D gripper proprioception.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parents[1])
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import torch
import numpy as np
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
    orig_make_processors = lt.make_pre_post_processors

    def _patched_make_processors(*args, **kwargs):
        preprocessor, postprocessor = orig_make_processors(*args, **kwargs)
        for step in preprocessor.steps:
            if cfg.tokenizer_max_length_override is not None and hasattr(step, "max_length"):
                old_ml = getattr(step, "max_length", None)
                step.max_length = int(cfg.tokenizer_max_length_override)
                if rank == 0:
                    logging.info("[robust_vla] Updated tokenizer max_length: %s -> %s", old_ml, step.max_length)
            if cfg.mask_eef_pose_in_normalizer:
                did_mask = False
                if hasattr(step, "stats") and isinstance(step.stats, dict) and cfg.state_key in step.stats:
                    st = step.stats[cfg.state_key]
                    if "mean" in st and "std" in st:
                        mean_arr = np.array(st["mean"], dtype=np.float32, copy=True)
                        std_arr = np.array(st["std"], dtype=np.float32, copy=True)
                        mean_arr[:6] = 0.0
                        std_arr[:6] = 1e6
                        st["mean"] = mean_arr
                        st["std"] = std_arr
                        did_mask = True
                if hasattr(step, "_tensor_stats") and cfg.state_key in step._tensor_stats:
                    tstats = step._tensor_stats[cfg.state_key]
                    if "mean" in tstats and "std" in tstats:
                        tstats["mean"][:6] = 0.0
                        tstats["std"][:6] = 1e6
                        did_mask = True
                if did_mask and rank == 0:
                    logging.info("[robust_vla] Enabled gripper-only state masking (mean[:6]=0, std[:6]=1e6)")
        return preprocessor, postprocessor

    def _robust_preprocess(batch, camera_keys, rename_map, preprocessor):
        for cam_key in camera_keys:
            if cam_key in batch and batch[cam_key].dtype == torch.uint8:
                batch[cam_key] = batch[cam_key].to(dtype=torch.float32) / 255.0
        batch = augmenter(batch)
        return orig_preprocess(batch, camera_keys, rename_map, preprocessor)

    lt.make_pre_post_processors = _patched_make_processors
    lt._preprocess_dataset_batch = _robust_preprocess

    if rank == 0:
        logging.info(
            "[robust_vla] Active robustness config=%s (v2_para=%s, zoom_blur=%s, max_sigma=%.1f, "
            "tok_len=%s, mask_eef_pose=%s, main_drop=%.2f)",
            aug_cfg_path,
            cfg.paraphrase_v2,
            cfg.enable_zoom_blur,
            cfg.gaussian_blur_max_sigma,
            cfg.tokenizer_max_length_override,
            cfg.mask_eef_pose_in_normalizer,
            cfg.main_cam_dropout_prob,
        )

    lt.main()


if __name__ == "__main__":
    main()

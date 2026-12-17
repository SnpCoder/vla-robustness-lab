#!/usr/bin/env python3
"""Convert collected ManiSkill3 GPU `.npz` episodes into a standard LeRobotDataset v3.0."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo-id", default="local/maniskill3_pickcube_gpu")
    parser.add_argument("--task", default="pick up the red cube and lift it to the target goal")
    args = parser.parse_args()

    files = sorted(Path(args.npz_dir).glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"No ep_*.npz files found in {args.npz_dir}")

    sample = np.load(files[0])
    h, w, c = sample["rgb"].shape[1:]
    state_dim = sample["state"].shape[1]
    act_dim = sample["action"].shape[1]

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    features = {
        "observation.images.image": {
            "dtype": "video",
            "shape": (h, w, c),
            "names": ["height", "width", "channel"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": ["state"],
        },
        "action": {
            "dtype": "float32",
            "shape": (act_dim,),
            "names": ["actions"],
        },
    }
    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=20,
        features=features,
        root=out_dir,
        robot_type="panda",
        use_videos=True,
        image_writer_threads=4,
    )
    for f in files:
        ep = np.load(f)
        for t in range(len(ep["action"])):
            ds.add_frame({
                "observation.images.image": ep["rgb"][t],
                "observation.state": ep["state"][t],
                "action": ep["action"][t],
                "task": args.task,
            })
        ds.save_episode()
    ds.finalize()
    print(f"Converted {ds.meta.total_episodes} episodes ({ds.meta.total_frames} frames) into LeRobotDataset v3 at {out_dir}")


if __name__ == "__main__":
    main()

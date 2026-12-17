#!/usr/bin/env python3
"""Merge cached `lerobot/libero` with newly generated 3D distillation shards."""

from __future__ import annotations

import argparse
import os
import shutil
import stat
from pathlib import Path

import pandas as pd

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata


def _prepare_staged_libero(base_meta: LeRobotDatasetMetadata, staging_dir: Path) -> Path:
    """Create a zero-copy symlinked staging dir for `lerobot/libero` adding v3 episode columns."""
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    for subdir in ("data", "videos"):
        os.symlink(base_meta.root / subdir, staging_dir / subdir, target_is_directory=True)

    meta_out = staging_dir / "meta"
    meta_out.mkdir(parents=True, exist_ok=True)
    for meta_file in ("info.json", "stats.json", "tasks.parquet"):
        src = base_meta.root / "meta" / meta_file
        if src.exists():
            os.symlink(src, meta_out / meta_file)

    ep_files = sorted((base_meta.root / "meta" / "episodes").rglob("*.parquet"))
    task_idx_to_str = {int(row["task_index"]): str(task_str) for task_str, row in base_meta.tasks.iterrows()}

    # Build episode_index -> unique sorted task strings from data parquets if `tasks` col is missing
    ep_to_tasks: dict[int, list[str]] | None = None
    first_df = pd.read_parquet(ep_files[0])
    if "tasks" not in first_df.columns:
        ep_sets: dict[int, set[str]] = {}
        for df_path in sorted((base_meta.root / "data").rglob("*.parquet")):
            ddf = pd.read_parquet(df_path, columns=["episode_index", "task_index"])
            for ei, ti in ddf.drop_duplicates().itertuples(index=False):
                ep_sets.setdefault(int(ei), set()).add(task_idx_to_str[int(ti)])
        ep_to_tasks = {ei: sorted(ts) for ei, ts in ep_sets.items()}

    for ep_path in ep_files:
        rel = ep_path.relative_to(base_meta.root)
        # Parse chunk_index / file_index from path: meta/episodes/chunk-XXX/file-YYY.parquet
        c_idx = int(rel.parts[2].split("-")[1])
        f_idx = int(rel.stem.split("-")[1])
        df = pd.read_parquet(ep_path)
        if "meta/episodes/chunk_index" not in df.columns:
            df["meta/episodes/chunk_index"] = c_idx
        if "meta/episodes/file_index" not in df.columns:
            df["meta/episodes/file_index"] = f_idx
        if "tasks" not in df.columns and ep_to_tasks is not None:
            df["tasks"] = [ep_to_tasks[int(ei)] for ei in df["episode_index"]]
        out_p = staging_dir / rel
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_p)

    return staging_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--output-repo-id", default="local/libero_v2_merged")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    tmp_merge_dir = out_dir.parent / ".tmp_merge"
    tmp_merge_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmp_merge_dir)

    staging_libero = out_dir.parent / ".staging_lerobot_libero"

    # HF Hub cached video/parquet files are 0444 read-only; ensure copied files in out_dir are writable
    # so aggregate_videos's in-place concatenation never hits PermissionError.
    orig_copy = shutil.copy

    def _writable_copy(src, dst, *cb_args, **cb_kwargs):
        res = orig_copy(src, dst, *cb_args, **cb_kwargs)
        try:
            if str(out_dir) in str(dst) and os.path.isfile(dst):
                os.chmod(dst, stat.S_IMODE(os.stat(dst).st_mode) | stat.S_IWUSR)
        except OSError:
            pass
        return res

    shutil.copy = _writable_copy
    try:
        base_meta = LeRobotDatasetMetadata("lerobot/libero")
        if "meta/episodes/chunk_index" not in base_meta.episodes.column_names:
            staged_root = _prepare_staged_libero(base_meta, staging_libero)
            base_ds = LeRobotDataset("lerobot/libero", root=staged_root, video_backend="torchcodec")
            print(f"Loaded staged lerobot/libero from {staged_root}: cols={base_ds.meta.episodes.column_names}")
        else:
            base_ds = LeRobotDataset("lerobot/libero", video_backend="torchcodec")

        datasets_to_merge = [base_ds]
        for idx, sd in enumerate(args.shard_dirs):
            ds = LeRobotDataset(
                repo_id=f"local/libero_3d_distill_shard{idx}",
                root=Path(sd),
                video_backend="torchcodec",
            )
            print(f"Loaded shard {sd}: episodes={ds.meta.total_episodes}, frames={ds.meta.total_frames}")
            datasets_to_merge.append(ds)

        merged = merge_datasets(
            datasets=datasets_to_merge,
            output_repo_id=args.output_repo_id,
            output_dir=out_dir,
        )
    finally:
        shutil.copy = orig_copy
        shutil.rmtree(tmp_merge_dir, ignore_errors=True)
        shutil.rmtree(staging_libero, ignore_errors=True)
    print(
        f"Merged dataset ready at {out_dir}: "
        f"episodes={merged.meta.total_episodes}, frames={merged.meta.total_frames}, tasks={merged.meta.total_tasks}"
    )


if __name__ == "__main__":
    main()

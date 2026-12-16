#!/usr/bin/env python3
"""Build a reproducible stratified 7-axis OOD evaluation manifest for LIBERO-plus."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
CATEGORIES = [
    "Objects Layout",
    "Camera Viewpoints",
    "Robot Initial States",
    "Language Instructions",
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
]


def stratified_sample(items: list[tuple[int, dict]], k: int, rng: random.Random) -> list[tuple[int, dict]]:
    by_diff: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for idx, item in items:
        by_diff[int(item.get("difficulty_level") or 0)].append((idx, item))

    for d in by_diff:
        rng.shuffle(by_diff[d])

    selected: list[tuple[int, dict]] = []
    diffs = sorted(by_diff.keys())
    while len(selected) < k:
        progressed = False
        for d in diffs:
            if by_diff[d] and len(selected) < k:
                selected.append(by_diff[d].pop())
                progressed = True
        if not progressed:
            break
    selected.sort(key=lambda x: x[0])
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--classification-json",
        default="/home/xianchangdeng/workspace/embodied-ai/third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json",
    )
    parser.add_argument("--per-suite-category", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        default="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab/configs/libero_plus_stratified_420.json",
    )
    args = parser.parse_args()

    cls_data = json.loads(Path(args.classification_json).read_text())
    rng = random.Random(args.seed)

    manifest = {
        "seed": args.seed,
        "per_suite_category": args.per_suite_category,
        "categories": CATEGORIES,
        "suites": {},
    }

    total = 0
    for suite in SUITES:
        items = cls_data[suite]
        by_cat: dict[str, list[tuple[int, dict]]] = defaultdict(list)
        for task_id, item in enumerate(items):
            by_cat[item["category"]].append((task_id, item))

        suite_entries = []
        for cat in CATEGORIES:
            picked = stratified_sample(by_cat[cat], args.per_suite_category, rng)
            for task_id, item in picked:
                suite_entries.append({
                    "task_id": task_id,
                    "name": item["name"],
                    "category": cat,
                    "difficulty_level": int(item.get("difficulty_level") or 0),
                })
        suite_entries.sort(key=lambda x: x["task_id"])
        manifest["suites"][suite] = {
            "task_ids": [e["task_id"] for e in suite_entries],
            "entries": suite_entries,
        }
        total += len(suite_entries)

    manifest["total_variants"] = total
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {out_path} with {total} stratified OOD variants ({args.per_suite_category} per suite x category).")


if __name__ == "__main__":
    main()

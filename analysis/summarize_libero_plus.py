#!/usr/bin/env python3
"""Summarize LIBERO-plus 7-axis OOD evaluation results using a frozen manifest."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def wilson_ci95(n_success: int, n_total: int) -> tuple[float, float]:
    if n_total == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = n_success / n_total
    denom = 1.0 + (z * z) / n_total
    center = (p + (z * z) / (2.0 * n_total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n_total)) / n_total)) / denom
    return (max(0.0, (center - margin) * 100.0), min(100.0, (center + margin) * 100.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--eval-dirs", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--title", default="LIBERO-plus 7-Axis OOD Robustness Report")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    meta_lookup: dict[tuple[str, int], dict] = {}
    for suite, sdata in manifest["suites"].items():
        for e in sdata["entries"]:
            meta_lookup[(suite, int(e["task_id"]))] = e

    records = []
    total_eval_s = 0.0
    for d in args.eval_dirs:
        info = json.loads((Path(d) / "eval_info.json").read_text())
        total_eval_s += float(info.get("overall", {}).get("eval_s", 0.0))
        for t in info.get("per_task", []):
            suite = t["task_group"]
            tid = int(t["task_id"])
            meta = meta_lookup.get((suite, tid), {})
            records.append({
                "suite": suite,
                "task_id": tid,
                "category": meta.get("category", "Unknown"),
                "difficulty_level": int(meta.get("difficulty_level", 0)),
                "name": meta.get("name", ""),
                "n_success": int(t["n_success"]),
                "n_episodes": int(t["n_episodes"]),
            })

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Aggregate by category (7 OOD axes)
    cat_order = manifest.get("categories", [])
    by_cat = defaultdict(lambda: [0, 0])
    by_suite = defaultdict(lambda: [0, 0])
    by_diff = defaultdict(lambda: [0, 0])
    tot_s, tot_n = 0, 0

    for r in records:
        by_cat[r["category"]][0] += r["n_success"]
        by_cat[r["category"]][1] += r["n_episodes"]
        by_suite[r["suite"]][0] += r["n_success"]
        by_suite[r["suite"]][1] += r["n_episodes"]
        by_diff[r["difficulty_level"]][0] += r["n_success"]
        by_diff[r["difficulty_level"]][1] += r["n_episodes"]
        tot_s += r["n_success"]
        tot_n += r["n_episodes"]

    md = [f"# {args.title}", ""]
    md.append("## 1. 7-Axis Perturbation Robustness Summary")
    md.append("")
    md.append("| Perturbation Axis | Success / Total | Success Rate | 95% Wilson CI |")
    md.append("|---|---:|---:|---:|")
    for cat in cat_order:
        s, n = by_cat[cat]
        rate = s / n * 100.0 if n else 0.0
        lo, hi = wilson_ci95(s, n)
        md.append(f"| **{cat}** | {s} / {n} | **{rate:.1f}%** | [{lo:.1f}%, {hi:.1f}%] |")
    o_rate = tot_s / tot_n * 100.0 if tot_n else 0.0
    o_lo, o_hi = wilson_ci95(tot_s, tot_n)
    md.append(f"| **Overall (All 7 Axes)** | **{tot_s} / {tot_n}** | **{o_rate:.1f}%** | **[{o_lo:.1f}%, {o_hi:.1f}%]** |")

    md.extend(["", "## 2. Suite-Level OOD Summary", "", "| Suite | Success / Total | OOD Success Rate | 95% Wilson CI |", "|---|---:|---:|---:|"])
    for suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10"]:
        s, n = by_suite[suite]
        rate = s / n * 100.0 if n else 0.0
        lo, hi = wilson_ci95(s, n)
        md.append(f"| `{suite}` | {s} / {n} | **{rate:.1f}%** | [{lo:.1f}%, {hi:.1f}%] |")

    md.extend(["", "## 3. Difficulty-Level Breakdown", "", "| Difficulty Level | Success / Total | Success Rate |", "|---:|---:|---:|"])
    for d in sorted(by_diff.keys()):
        s, n = by_diff[d]
        rate = s / n * 100.0 if n else 0.0
        md.append(f"| Level {d} | {s} / {n} | {rate:.1f}% |")

    md.extend(["", f"- Cumulative GPU eval time: `{total_eval_s:.1f}s` ({total_eval_s / max(tot_n, 1):.2f}s / episode)"])
    (out_dir / "summary_ood.md").write_text("\n".join(md) + "\n")

    with (out_dir / "summary_ood_variants.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["suite", "task_id", "category", "difficulty_level", "n_success", "n_episodes", "name"])
        w.writeheader()
        w.writerows(records)

    print("\n".join(md[:15]))
    print(f"\nSaved: {out_dir / 'summary_ood.md'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Merge one or more LeRobot eval_info.json outputs into a benchmark report."""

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


def load_eval_dirs(eval_dirs: list[Path]):
    per_task = []
    task_descs: dict[str, str] = {}
    total_eval_s = 0.0

    for d in eval_dirs:
        info_path = d / "eval_info.json"
        if not info_path.exists():
            raise FileNotFoundError(f"Missing eval_info.json in {d}")
        with info_path.open() as f:
            info = json.load(f)
        per_task.extend(info.get("per_task", []))
        total_eval_s += float(info.get("overall", {}).get("eval_s", 0.0))

        desc_path = d / "task_descriptions.json"
        if desc_path.exists():
            with desc_path.open() as f:
                raw_desc = json.load(f)
            if isinstance(raw_desc, dict):
                for k, v in raw_desc.items():
                    task_descs[str(k)] = str(v)

    return per_task, task_descs, total_eval_s


def main():
    parser = argparse.ArgumentParser(description="Summarize LIBERO evaluation results.")
    parser.add_argument("--eval-dirs", nargs="+", required=True, help="One or more eval output dirs")
    parser.add_argument("--out-dir", required=True, help="Directory to write summary files")
    parser.add_argument("--title", default="LIBERO 4-Suite Formal Evaluation", help="Report title")
    args = parser.parse_args()

    eval_dirs = [Path(p) for p in args.eval_dirs]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per_task, task_descs, total_eval_s = load_eval_dirs(eval_dirs)

    suite_order = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    groups = defaultdict(list)
    for t in per_task:
        groups[t["task_group"]].append(t)

    ordered_suites = [s for s in suite_order if s in groups] + [
        s for s in sorted(groups.keys()) if s not in suite_order
    ]

    # 1. Compute suite & overall stats
    suite_rows = []
    tot_succ, tot_ep = 0, 0
    for suite in ordered_suites:
        tasks = sorted(groups[suite], key=lambda x: x["task_id"])
        s_succ = sum(int(t["n_success"]) for t in tasks)
        s_ep = sum(int(t["n_episodes"]) for t in tasks)
        tot_succ += s_succ
        tot_ep += s_ep
        rate = (s_succ / s_ep * 100.0) if s_ep else 0.0
        lo, hi = wilson_ci95(s_succ, s_ep)
        suite_rows.append((suite, len(tasks), s_succ, s_ep, rate, lo, hi))

    overall_rate = (tot_succ / tot_ep * 100.0) if tot_ep else 0.0
    o_lo, o_hi = wilson_ci95(tot_succ, tot_ep)

    # 2. Write per-task CSV
    csv_path = out_dir / "summary_per_task.csv"
    task_records = []
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["suite", "task_id", "description", "n_success", "n_episodes", "success_rate", "ci95_low", "ci95_high"])
        for suite in ordered_suites:
            for t in sorted(groups[suite], key=lambda x: x["task_id"]):
                tid = int(t["task_id"])
                ns = int(t["n_success"])
                ne = int(t["n_episodes"])
                rate = (ns / ne * 100.0) if ne else 0.0
                lo, hi = wilson_ci95(ns, ne)
                desc = task_descs.get(f"{suite}_{tid}", task_descs.get(str(tid), ""))
                writer.writerow([suite, tid, desc, ns, ne, f"{rate:.1f}", f"{lo:.1f}", f"{hi:.1f}"])

                failed_videos = []
                metrics = t.get("metrics", {})
                successes = metrics.get("successes", [])
                vpaths = metrics.get("video_paths", [])
                for idx, ok in enumerate(successes):
                    if not ok:
                        vp = vpaths[idx] if idx < len(vpaths) else ""
                        failed_videos.append((idx, vp))
                task_records.append({
                    "suite": suite,
                    "task_id": tid,
                    "description": desc,
                    "n_success": ns,
                    "n_episodes": ne,
                    "rate": rate,
                    "failed_videos": failed_videos,
                })

    # 3. Write Markdown report
    md_lines = [
        f"# {args.title}",
        "",
        "## 1. Suite-Level Summary",
        "",
        "| Suite | Tasks | Success / Total | Success Rate | 95% Wilson CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for suite, n_tasks, s_succ, s_ep, rate, lo, hi in suite_rows:
        md_lines.append(f"| `{suite}` | {n_tasks} | {s_succ} / {s_ep} | **{rate:.1f}%** | [{lo:.1f}%, {hi:.1f}%] |")
    md_lines.append(
        f"| **Overall** | **{sum(r[1] for r in suite_rows)}** | **{tot_succ} / {tot_ep}** | **{overall_rate:.1f}%** | **[{o_lo:.1f}%, {o_hi:.1f}%]** |"
    )
    md_lines.extend([
        "",
        f"- Cumulative GPU eval time (sum across workers): `{total_eval_s:.1f}s` ({total_eval_s / max(tot_ep, 1):.2f}s / episode)",
        "",
        "## 2. Hardest Tasks (Lowest Success Rate)",
        "",
        "| Suite | Task ID | Success | Rate | Task Description |",
        "|---|---:|---:|---:|---|",
    ])
    hardest = sorted(task_records, key=lambda r: (r["rate"], r["suite"], r["task_id"]))[:15]
    for r in hardest:
        md_lines.append(
            f"| `{r['suite']}` | {r['task_id']} | {r['n_success']}/{r['n_episodes']} | {r['rate']:.1f}% | {r['description']} |"
        )

    md_lines.extend([
        "",
        "## 3. Per-Task Breakdown",
        "",
        "| Suite | Task ID | Success | Rate | Task Description |",
        "|---|---:|---:|---:|---|",
    ])
    for r in task_records:
        md_lines.append(
            f"| `{r['suite']}` | {r['task_id']} | {r['n_success']}/{r['n_episodes']} | {r['rate']:.1f}% | {r['description']} |"
        )

    md_path = out_dir / "summary.md"
    md_path.write_text("\n".join(md_lines) + "\n")

    # 4. Write failed video index for manual failure-mode taxonomy
    fail_lines = ["# Failed Episodes Video Index", ""]
    for r in sorted(task_records, key=lambda x: (x["rate"], x["suite"], x["task_id"])):
        if not r["failed_videos"]:
            continue
        fail_lines.append(
            f"### `{r['suite']}` Task {r['task_id']} ({r['n_success']}/{r['n_episodes']} = {r['rate']:.1f}%) — {r['description']}"
        )
        for ep_ix, vp in r["failed_videos"]:
            fail_lines.append(f"- ep {ep_ix}: `{vp}`")
        fail_lines.append("")
    (out_dir / "failed_episodes.md").write_text("\n".join(fail_lines))

    # Print summary to stdout
    print("\n".join(md_lines[: 10 + len(suite_rows)]))
    print(f"\nSaved: {md_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {out_dir / 'failed_episodes.md'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate publication-quality figures for the Robust-VLA portfolio & README."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_suite_rates(summary_csv: Path) -> dict[str, float]:
    by_suite: dict[str, list[int]] = {}
    with summary_csv.open() as f:
        for row in csv.DictReader(f):
            s = row["suite"]
            by_suite.setdefault(s, [0, 0])
            by_suite[s][0] += int(row["n_success"])
            by_suite[s][1] += int(row["n_episodes"])
    out = {s: v[0] / v[1] * 100.0 for s, v in by_suite.items()}
    tot_s = sum(v[0] for v in by_suite.values())
    tot_n = sum(v[1] for v in by_suite.values())
    out["overall"] = tot_s / tot_n * 100.0 if tot_n else 0.0
    return out


def _read_ood_axes(variants_csv: Path) -> dict[str, float]:
    by_cat: dict[str, list[int]] = {}
    with variants_csv.open() as f:
        for row in csv.DictReader(f):
            c = row["category"]
            by_cat.setdefault(c, [0, 0])
            by_cat[c][0] += int(row["n_success"])
            by_cat[c][1] += int(row["n_episodes"])
    return {c: v[0] / v[1] * 100.0 for c, v in by_cat.items()}


def plot_id_comparison(reports_root: Path, out_dir: Path) -> None:
    models = [
        ("SmolVLA 50k\n(n=50 default)", reports_root / "smolvla_50k_baseline/summary_per_task.csv", "#7f8c8d"),
        ("SmolVLA 50k\n(n=10 closed-loop)", reports_root / "smolvla_50k_n10/summary_per_task.csv", "#2980b9"),
        ("SmolVLA Robust-V1\n(n=10, Ours)", reports_root / "smolvla_robust_v1_n10/summary_per_task.csv", "#27ae60"),
        ("Pi0.5 SOTA\n(Reference)", reports_root / "pi05_sota_ref/summary_per_task.csv", "#8e44ad"),
        ("DM0.5 SOTA\n(Reference)", reports_root / "dm05_sota_ref/summary_per_task.csv", "#e67e22"),
    ]
    avail = [(label, _read_suite_rates(p), col) for label, p, col in models if p.exists()]
    if not avail:
        return

    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "overall"]
    labels = ["Spatial", "Object", "Goal", "Long (10)", "Overall"]
    x = np.arange(len(suites))
    w = 0.8 / len(avail)

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
    for idx, (name, rates, color) in enumerate(avail):
        vals = [rates.get(s, 0.0) for s in suites]
        bars = ax.bar(x + (idx - (len(avail) - 1) / 2) * w, vals, width=w * 0.92, label=name, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Success Rate (%)", fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_title("Standard LIBERO 4-Suite Benchmark (400 Episodes, seed=42)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_libero_id_comparison.png")
    plt.close(fig)
    print(f"Saved {out_dir / 'fig1_libero_id_comparison.png'}")


def plot_ood_radar(reports_root: Path, out_dir: Path) -> None:
    series = [
        ("SmolVLA 50k Baseline (n=10)", reports_root / "libero_plus_smolvla_50k_n10/summary_ood_variants.csv", "#e74c3c"),
        ("SmolVLA Robust-V1 (Ours)", reports_root / "libero_plus_smolvla_robust_v1_n10/summary_ood_variants.csv", "#27ae60"),
    ]
    avail = [(name, _read_ood_axes(p), col) for name, p, col in series if p.exists()]
    if not avail:
        return

    axes_names = [
        "Objects Layout",
        "Camera Viewpoints",
        "Robot Initial States",
        "Language Instructions",
        "Light Conditions",
        "Background Textures",
        "Sensor Noise",
    ]
    short_names = [
        "Objects\nLayout",
        "Camera\nViewpoints",
        "Robot Init\nStates",
        "Language\nParaphrase",
        "Light\nConditions",
        "Background\nTextures",
        "Sensor\nNoise",
    ]
    n = len(axes_names)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7.2, 6.4), subplot_kw=dict(polar=True), dpi=200)
    for name, scores, col in avail:
        vals = [scores.get(a, 0.0) for a in axes_names]
        vals += vals[:1]
        ax.plot(angles, vals, color=col, linewidth=2.2, label=f"{name} (avg {np.mean(vals[:-1]):.1f}%)")
        ax.fill(angles, vals, color=col, alpha=0.18)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(short_names, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=8)
    ax.set_title("LIBERO-plus 7-Axis OOD Robustness (420 Stratified Variants)", y=1.08, fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.08), fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_libero_plus_7axis_radar.png")
    plt.close(fig)
    print(f"Saved {out_dir / 'fig2_libero_plus_7axis_radar.png'}")


def plot_latency_pareto(track_b_dir: Path, out_dir: Path) -> None:
    b1_files = sorted(track_b_dir.glob("b1_*.json"))
    b2_files = sorted(track_b_dir.glob("b2_*.json"))
    if not b1_files and not b2_files:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)

    # Left: Denoising steps Pareto (Hz vs Success)
    ax = axes[0]
    pts = [json.loads(p.read_text()) for p in b1_files]
    bf16_pts = sorted([p for p in pts if p["bf16"]], key=lambda d: d["chunk_hz"])
    fp32_pts = [p for p in pts if not p["bf16"]]
    if bf16_pts:
        ax.plot(
            [p["chunk_hz"] for p in bf16_pts],
            [p["success_rate"] for p in bf16_pts],
            "o-",
            color="#2980b9",
            linewidth=2.2,
            markersize=7,
            label="BF16 (num_steps=10,5,2,1)",
        )
        for p in bf16_pts:
            ax.annotate(
                f"steps={p['num_steps']}\n({p['infer_mean_ms']:.0f}ms)",
                (p["chunk_hz"], p["success_rate"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
            )
    if fp32_pts:
        for p in fp32_pts:
            ax.scatter([p["chunk_hz"]], [p["success_rate"]], color="#e74c3c", s=70, marker="s", label="FP32 (steps=10)")
            ax.annotate(
                f"FP32\n({p['infer_mean_ms']:.0f}ms)",
                (p["chunk_hz"], p["success_rate"]),
                textcoords="offset points",
                xytext=(0, -18),
                ha="center",
                fontsize=8,
                color="#e74c3c",
            )
    ax.set_xlabel("Chunk Inference Frequency (Hz)", fontsize=10)
    ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=10)
    ax.set_title("Flow-Matching Denoising Pareto Frontier", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5)

    # Right: Latency stress test (0 / 50 / 100 / 200 ms)
    ax2 = axes[1]
    base_pt = next((p for p in bf16_pts if p["num_steps"] == 5), None)
    b2_pts = [json.loads(p.read_text()) for p in b2_files]
    colors = {"sync_stall": "#e74c3c", "async_skip": "#2980b9", "async_ensemble": "#27ae60"}
    labels = {
        "sync_stall": "Sync Blocking (Stall)",
        "async_skip": "Async Lookahead (Skip-Ahead)",
        "async_ensemble": "Async Lookahead + Temporal Ensemble",
    }
    for mode in ["sync_stall", "async_skip", "async_ensemble"]:
        mpts = sorted([p for p in b2_pts if p["mode"] == mode], key=lambda d: d["latency_ms_sim"])
        xs = ([0] if base_pt else []) + [p["latency_ms_sim"] for p in mpts]
        ys = ([base_pt["success_rate"]] if base_pt else []) + [p["success_rate"] for p in mpts]
        if xs:
            ax2.plot(xs, ys, "o-", color=colors[mode], linewidth=2.2, markersize=6, label=labels[mode])

    ax2.set_xlabel("Simulated Inference Latency (ms @ 20 Hz)", fontsize=10)
    ax2.set_ylabel("Closed-Loop Success Rate (%)", fontsize=10)
    ax2.set_title("Closed-Loop Latency Stress Test", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_latency_pareto.png")
    plt.close(fig)
    print(f"Saved {out_dir / 'fig3_latency_pareto.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-root", default="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab/outputs/reports")
    parser.add_argument("--out-dir", default="/home/xianchangdeng/workspace/embodied-ai/vla-robustness-lab/outputs/figures")
    args = parser.parse_args()

    reports_root = Path(args.reports_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_id_comparison(reports_root, out_dir)
    plot_ood_radar(reports_root, out_dir)
    plot_latency_pareto(reports_root / "track_b_latency", out_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Benchmark ManiSkill3 GPU-parallel visual & state simulation scaling on NVIDIA A800."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import torch
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, FlattenRGBDObservationWrapper


def _query_gpu_telemetry(gpu_id: int) -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=power.draw,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        pwr, util, mem = [float(x.strip()) for x in out.split(",")]
        return {"power_w": pwr, "gpu_util_pct": util, "vram_mib": mem}
    except Exception:
        return {"power_w": 0.0, "gpu_util_pct": 0.0, "vram_mib": 0.0}


def bench_one(env_id: str, obs_mode: str, num_envs: int, n_steps: int, gpu_id: int) -> dict:
    env = gym.make(
        env_id,
        num_envs=num_envs,
        obs_mode=obs_mode,
        control_mode="pd_ee_delta_pose",
        render_mode="rgb_array",
        sensor_configs=dict(width=128, height=128) if "rgb" in obs_mode else None,
    )
    if "rgb" in obs_mode:
        env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)

    device = env.unwrapped.device
    try:
        with torch.inference_mode():
            env.reset(seed=42)
            # Warmup
            for _ in range(10):
                act = 2.0 * torch.rand(env.action_space.shape, device=device) - 1.0
                env.step(act)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            powers, utils = [], []
            for s in range(n_steps):
                act = 2.0 * torch.rand(env.action_space.shape, device=device) - 1.0
                env.step(act)
                if s % max(1, n_steps // 5) == 0:
                    tel = _query_gpu_telemetry(gpu_id)
                    powers.append(tel["power_w"])
                    utils.append(tel["gpu_util_pct"])
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tel_end = _query_gpu_telemetry(gpu_id)
            vram_gb = max(torch.cuda.max_memory_allocated() / (1024 ** 3), tel_end["vram_mib"] / 1024.0)
            fps = (num_envs * n_steps) / dt
            return {
                "env_id": env_id,
                "obs_mode": obs_mode,
                "num_envs": num_envs,
                "n_steps": n_steps,
                "wall_s": round(dt, 3),
                "fps": round(fps, 1),
                "avg_power_w": round(sum(powers) / max(len(powers), 1), 1),
                "max_power_w": round(max(powers) if powers else tel_end["power_w"], 1),
                "avg_gpu_util_pct": round(sum(utils) / max(len(utils), 1), 1),
                "vram_gb": round(vram_gb, 2),
            }
    finally:
        env.close()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="PickCube-v1")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    results = []
    for obs_mode in ["state", "rgb"]:
        for n in [64, 128, 256, 512, 1024]:
            try:
                res = bench_one(args.env_id, obs_mode, n, args.n_steps, args.gpu_id)
                print(
                    f"[{obs_mode:5s} | num_envs={n:4d}] FPS={res['fps']:9.1f} | "
                    f"Power={res['avg_power_w']:5.1f}W (peak {res['max_power_w']:5.1f}W) | "
                    f"Util={res['avg_gpu_util_pct']:4.0f}% | VRAM={res['vram_gb']:4.2f}GB"
                )
                results.append(res)
            except Exception as exc:
                print(f"[{obs_mode:5s} | num_envs={n:4d}] FAILED: {exc}")
                results.append({"env_id": args.env_id, "obs_mode": obs_mode, "num_envs": n, "error": str(exc)})

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved scaling benchmark to {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Collect GPU-parallel synthetic demonstrations from a trained ManiSkill3 PPO teacher.

Supports both:
- State PPO teacher checkpoints (`"obs_dim" in ckpt`): queries the privileged 42D state teacher
  via `obs_mode="state_dict+rgb"` while exporting ONLY non-privileged 128x128 RGB + 29D proprioception
  + 4D actions to `.npz` shards (clean Privileged-Teacher-to-Visual-Student distillation).
- Legacy Visual PPO checkpoints (`"img_channels" in ckpt`).

A companion loader (`convert_to_lerobot_v3.py`) in the `lerobot` env converts the `.npz` shards into
a standard `LeRobotDataset v3.0`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np
import torch
from mani_skill.utils.common import flatten_state_dict
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

from train_state_ppo import StateActorCritic
from train_visual_ppo import VisualActorCritic, make_gpu_env


PROPRIO_EXTRA_KEYS = ("is_grasped", "tcp_pose", "goal_pos")


def _export_from_state_teacher(ckpt: dict, num_envs: int, target_episodes: int, out_dir: Path, img_size: int) -> int:
    control_mode = ckpt.get("control_mode", "pd_ee_delta_pos")
    raw_env = gym.make(
        ckpt["env_id"],
        num_envs=num_envs,
        obs_mode="state_dict+rgb",
        control_mode=control_mode,
        render_mode="rgb_array",
        sensor_configs=dict(width=img_size, height=img_size),
    )
    if isinstance(raw_env.action_space, gym.spaces.Dict):
        raw_env = FlattenActionSpaceWrapper(raw_env)
    envs = ManiSkillVectorEnv(raw_env, auto_reset=True, ignore_terminations=True, record_metrics=True)
    device = envs.device

    agent = StateActorCritic(ckpt["obs_dim"], ckpt["action_dim"]).to(device)
    agent.load_state_dict(ckpt["model_state_dict"])
    agent.eval()

    obs, _ = envs.reset(seed=2026)
    buf_rgb = [[] for _ in range(num_envs)]
    buf_state = [[] for _ in range(num_envs)]
    buf_act = [[] for _ in range(num_envs)]
    saved = 0

    with torch.no_grad():
        for _step in range(500):
            if saved >= target_episodes:
                break
            full_state = flatten_state_dict(dict(agent=obs["agent"], extra=obs["extra"]), use_torch=True)
            act = torch.clamp(agent.actor_mean(full_state), -1.0, 1.0)

            proprio = flatten_state_dict(
                dict(agent=obs["agent"], extra={k: obs["extra"][k] for k in PROPRIO_EXTRA_KEYS}),
                use_torch=True,
            )
            rgb_np = obs["sensor_data"]["base_camera"]["rgb"].cpu().numpy()
            state_np = proprio.cpu().numpy()
            act_np = act.cpu().numpy()

            for i in range(num_envs):
                buf_rgb[i].append(rgb_np[i])
                buf_state[i].append(state_np[i])
                buf_act[i].append(act_np[i])

            obs, _, term, trunc, info = envs.step(act)
            done_mask = (term | trunc).cpu().numpy()
            if "final_info" in info and "_final_info" in info:
                ep_info = info["final_info"]["episode"]
                succ_arr = ep_info["success_at_end"].cpu().numpy()
                succ_once_arr = ep_info["success_once"].cpu().numpy()
            else:
                succ_arr = np.zeros(num_envs, dtype=bool)
                succ_once_arr = np.zeros(num_envs, dtype=bool)

            for i in range(num_envs):
                if done_mask[i]:
                    if succ_arr[i] and saved < target_episodes:
                        np.savez_compressed(
                            out_dir / f"ep_{saved:04d}.npz",
                            rgb=np.asarray(buf_rgb[i], dtype=np.uint8),
                            state=np.asarray(buf_state[i], dtype=np.float32),
                            action=np.asarray(buf_act[i], dtype=np.float32),
                        )
                        saved += 1
                    buf_rgb[i].clear()
                    buf_state[i].clear()
                    buf_act[i].clear()
            if done_mask.any():
                _ = succ_once_arr

    envs.close()
    return saved


def _export_from_visual_policy(ckpt: dict, num_envs: int, target_episodes: int, out_dir: Path) -> int:
    envs = make_gpu_env(ckpt["env_id"], num_envs, img_size=ckpt["img_size"])
    device = envs.device

    agent = VisualActorCritic(ckpt["img_channels"], ckpt["state_dim"], ckpt["action_dim"]).to(device)
    agent.load_state_dict(ckpt["model_state_dict"])
    agent.eval()

    obs, _ = envs.reset(seed=2026)
    buf_rgb = [[] for _ in range(num_envs)]
    buf_state = [[] for _ in range(num_envs)]
    buf_act = [[] for _ in range(num_envs)]
    saved = 0

    with torch.no_grad():
        for _step in range(400):
            if saved >= target_episodes:
                break
            feat = agent._encode(obs["rgb"], obs["state"])
            act = torch.clamp(agent.actor_mean(feat), -1.0, 1.0)
            rgb_np = obs["rgb"].cpu().numpy()
            state_np = obs["state"].cpu().numpy()
            act_np = act.cpu().numpy()

            for i in range(num_envs):
                buf_rgb[i].append(rgb_np[i])
                buf_state[i].append(state_np[i])
                buf_act[i].append(act_np[i])

            obs, _, term, trunc, info = envs.step(act)
            done_mask = (term | trunc).cpu().numpy()
            if "final_info" in info and "_final_info" in info:
                succ_arr = info["final_info"]["episode"]["success_once"].cpu().numpy()
            else:
                succ_arr = np.zeros(num_envs, dtype=bool)

            for i in range(num_envs):
                if done_mask[i]:
                    if succ_arr[i] and saved < target_episodes:
                        np.savez_compressed(
                            out_dir / f"ep_{saved:04d}.npz",
                            rgb=np.asarray(buf_rgb[i], dtype=np.uint8),
                            state=np.asarray(buf_state[i], dtype=np.float32),
                            action=np.asarray(buf_act[i], dtype=np.float32),
                        )
                        saved += 1
                    buf_rgb[i].clear()
                    buf_state[i].clear()
                    buf_act[i].clear()

    envs.close()
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--target-episodes", type=int, default=120)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in out_dir.glob("ep_*.npz"):
        old_f.unlink()

    t0 = time.perf_counter()
    if "obs_dim" in ckpt:
        saved = _export_from_state_teacher(ckpt, args.num_envs, args.target_episodes, out_dir, args.img_size)
        teacher_mode = "state_teacher_to_rgb_distill"
    elif "img_channels" in ckpt:
        saved = _export_from_visual_policy(ckpt, args.num_envs, args.target_episodes, out_dir)
        teacher_mode = "visual_policy"
    else:
        raise ValueError(f"Unrecognized checkpoint format keys: {list(ckpt.keys())}")

    dt = time.perf_counter() - t0
    meta = {
        "env_id": ckpt["env_id"],
        "teacher_mode": teacher_mode,
        "img_size": args.img_size if "obs_dim" in ckpt else ckpt["img_size"],
        "episodes_saved": saved,
        "wall_s": round(dt, 2),
        "episodes_per_sec": round(saved / max(dt, 1e-3), 2),
    }
    (out_dir / "collection_meta.json").write_text(json.dumps(meta, indent=2))
    print("=== GPU-Parallel Synthetic Trajectory Collection Complete ===", meta, flush=True)


if __name__ == "__main__":
    main()

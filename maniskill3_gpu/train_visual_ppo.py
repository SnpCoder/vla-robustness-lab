#!/usr/bin/env python3
"""GPU-parallel Visual PPO (RGB + Proprioception) on ManiSkill3 PickCube-v1.

All simulation, rendering, rollout storage, GAE, and PPO gradient updates execute 100% on GPU
with zero CPU bottleneck. Saves checkpoint, learning curve JSON, and evaluation rollout video.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from mani_skill.utils.visualization.misc import images_to_video, tile_images
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper, FlattenRGBDObservationWrapper
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
from torch.distributions.normal import Normal


def layer_init(layer: nn.Module, std: float = math.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class VisualActorCritic(nn.Module):
    """NatureCNN + Proprioception fusion Actor-Critic operating directly on GPU tensors."""

    def __init__(self, img_channels: int, state_dim: int, action_dim: int):
        super().__init__()
        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(img_channels, 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        # Compute CNN output dim for 64x64 input
        with torch.no_grad():
            dummy = torch.zeros(1, img_channels, 64, 64)
            cnn_out = self.cnn(dummy).shape[1]

        self.fusion = nn.Sequential(
            layer_init(nn.Linear(cnn_out + state_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
        )
        self.actor_mean = layer_init(nn.Linear(256, action_dim), std=0.01)
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim) - 0.5)
        self.critic = layer_init(nn.Linear(256, 1), std=1.0)

    def _encode(self, rgb: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        # rgb: (B, H, W, C) uint8 -> (B, C, H, W) float32 [0, 1]
        x = rgb.permute(0, 3, 1, 2).float() / 255.0
        v_feat = self.cnn(x)
        return self.fusion(torch.cat([v_feat, state.float()], dim=-1))

    def get_value(self, rgb: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.critic(self._encode(rgb, state))

    def get_action_and_value(
        self, rgb: torch.Tensor, state: torch.Tensor, action: torch.Tensor | None = None
    ):
        feat = self._encode(rgb, state)
        mean = self.actor_mean(feat)
        std = torch.exp(self.actor_logstd.clamp(-3.0, 1.0)).expand_as(mean)
        probs = Normal(mean, std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(feat)


def make_gpu_env(env_id: str, num_envs: int, img_size: int = 64):
    env = gym.make(
        env_id,
        num_envs=num_envs,
        obs_mode="rgb",
        control_mode="pd_ee_delta_pose",
        render_mode="rgb_array",
        reward_mode="normalized_dense",
        sensor_configs=dict(width=img_size, height=img_size),
    )
    env = FlattenRGBDObservationWrapper(env, rgb=True, depth=False, state=True)
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    return ManiSkillVectorEnv(env, auto_reset=True, ignore_terminations=False, record_metrics=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="PickCube-v1")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--total-timesteps", type=int, default=2_500_000)
    parser.add_argument("--num-steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    envs = make_gpu_env(args.env_id, args.num_envs, img_size=args.img_size)
    device = envs.device
    obs, _ = envs.reset(seed=args.seed)

    img_h, img_w, img_c = obs["rgb"].shape[1:]
    state_dim = obs["state"].shape[1]
    action_dim = envs.single_action_space.shape[0]
    print(f"ManiSkill3 Visual PPO | env={args.env_id} | num_envs={args.num_envs} | rgb=({img_h},{img_w},{img_c}) | state={state_dim} | act={action_dim}")

    agent = VisualActorCritic(img_c, state_dim, action_dim).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    batch_size = args.num_envs * args.num_steps
    num_iterations = args.total_timesteps // batch_size
    minibatch_size = batch_size // 8

    obs_rgb = torch.zeros((args.num_steps, args.num_envs, img_h, img_w, img_c), dtype=torch.uint8, device=device)
    obs_state = torch.zeros((args.num_steps, args.num_envs, state_dim), dtype=torch.float32, device=device)
    actions = torch.zeros((args.num_steps, args.num_envs, action_dim), dtype=torch.float32, device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
    values = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)

    global_step = 0
    next_done = torch.zeros(args.num_envs, dtype=torch.float32, device=device)
    history = []
    t0 = time.perf_counter()

    for it in range(1, num_iterations + 1):
        ep_successes = []
        ep_returns = []

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_rgb[step] = obs["rgb"]
            obs_state[step] = obs["state"]
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(obs["rgb"], obs["state"])
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, terminations, truncations, infos = envs.step(torch.clamp(action, -1.0, 1.0))
            next_done = (terminations | truncations).float()
            rewards[step] = reward.view(-1)
            obs = next_obs

            if "final_info" in infos and "_final_info" in infos:
                mask = infos["_final_info"]
                ep_info = infos["final_info"]["episode"]
                ep_successes.extend(ep_info["success_once"][mask].float().cpu().tolist())
                ep_returns.extend(ep_info["return"][mask].float().cpu().tolist())

        # GAE
        with torch.no_grad():
            next_value = agent.get_value(obs["rgb"], obs["state"]).reshape(1, -1)
            advantages = torch.zeros_like(rewards)
            lastgaelam = 0
            gamma, gae_lambda = 0.8, 0.9
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        b_rgb = obs_rgb.reshape((-1, img_h, img_w, img_c))
        b_state = obs_state.reshape((-1, state_dim))
        b_actions = actions.reshape((-1, action_dim))
        b_logprobs = logprobs.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        b_inds = torch.randperm(batch_size, device=device)
        for _ in range(4):
            for start in range(0, batch_size, minibatch_size):
                mb_inds = b_inds[start : start + minibatch_size]
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_rgb[mb_inds], b_state[mb_inds], b_actions[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                mb_adv = b_advantages[mb_inds]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((newvalue.view(-1) - b_returns[mb_inds]) ** 2).mean()
                loss = pg_loss - 0.005 * entropy.mean() + 0.5 * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        elapsed = time.perf_counter() - t0
        sps = global_step / elapsed
        succ = float(np.mean(ep_successes)) * 100.0 if ep_successes else (history[-1]["success_rate"] if history else 0.0)
        ret = float(np.mean(ep_returns)) if ep_returns else (history[-1]["mean_return"] if history else 0.0)
        history.append({"step": global_step, "elapsed_s": round(elapsed, 1), "sps": round(sps, 0), "success_rate": round(succ, 2), "mean_return": round(ret, 2)})
        if it % 5 == 0 or it == num_iterations:
            print(f"[it={it:3d}/{num_iterations} step={global_step:8d}] SPS={sps:6.0f} | success={succ:5.1f}% | return={ret:6.2f} | {elapsed:5.1f}s")

    # Save weights & training history
    ckpt_path = out_dir / "visual_ppo_agent.pt"
    torch.save(
        {
            "model_state_dict": agent.state_dict(),
            "env_id": args.env_id,
            "img_size": args.img_size,
            "img_channels": img_c,
            "state_dim": state_dim,
            "action_dim": action_dim,
        },
        ckpt_path,
    )
    (out_dir / "ppo_history.json").write_text(json.dumps(history, indent=2))
    envs.close()

    # Deterministic 16-env video evaluation
    eval_envs = make_gpu_env(args.env_id, 16, img_size=args.img_size)
    obs, _ = eval_envs.reset(seed=999)
    frames = []
    eval_succ = torch.zeros(16, dtype=torch.bool, device=eval_envs.device)
    with torch.no_grad():
        for _ in range(50):
            frames.append(tile_images(eval_envs.render().cpu().numpy(), nrows=4))
            feat = agent._encode(obs["rgb"], obs["state"])
            act = torch.clamp(agent.actor_mean(feat), -1.0, 1.0)
            obs, _, term, trunc, info = eval_envs.step(act)
            if "success" in info:
                eval_succ |= info["success"].bool()
    eval_envs.close()
    images_to_video(frames, output_dir=str(out_dir), video_name="eval_visual_ppo_16envs", fps=20)
    final_eval_rate = float(eval_succ.float().mean().item() * 100.0)
    summary = {
        "env_id": args.env_id,
        "num_envs": args.num_envs,
        "total_timesteps": global_step,
        "wall_s": round(time.perf_counter() - t0, 1),
        "avg_sps": round(global_step / (time.perf_counter() - t0), 1),
        "final_train_success_pct": history[-1]["success_rate"],
        "deterministic_eval_16env_success_pct": round(final_eval_rate, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("=== Visual PPO Finished ===", summary)


if __name__ == "__main__":
    main()

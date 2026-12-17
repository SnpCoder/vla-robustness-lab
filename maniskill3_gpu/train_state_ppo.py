#!/usr/bin/env python3
"""GPU-parallel Privileged State PPO teacher on ManiSkill3 (1024 parallel envs on A800).

Uses CleanRL + ManiSkill3 reference hyperparameters (pd_ee_delta_pos 4D control,
separate Actor/Critic MLPs, truncation value bootstrapping) for rapid convergence,
followed by deterministic 16-env visual (128x128 RGB) rollout evaluation.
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
from mani_skill.utils.common import flatten_state_dict
from mani_skill.utils.visualization.misc import images_to_video, tile_images
from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
from torch.distributions.normal import Normal


def layer_init(layer: nn.Module, std: float = math.sqrt(2), bias_const: float = 0.0) -> nn.Module:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class StateActorCritic(nn.Module):
    """Separate Actor and Critic MLPs for GPU-parallel state-based PPO."""

    def __init__(self, obs_dim: int, action_dim: int):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, action_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.ones(1, action_dim) * -0.5)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(x)


def make_state_env(env_id: str, num_envs: int, control_mode: str = "pd_ee_delta_pos"):
    env = gym.make(
        env_id,
        num_envs=num_envs,
        obs_mode="state",
        control_mode=control_mode,
        reward_mode="normalized_dense",
        reconfiguration_freq=0,
    )
    if isinstance(env.action_space, gym.spaces.Dict):
        env = FlattenActionSpaceWrapper(env)
    return ManiSkillVectorEnv(env, auto_reset=True, ignore_terminations=True, record_metrics=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="PickCube-v1")
    parser.add_argument("--control-mode", default="pd_ee_delta_pos")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--total-timesteps", type=int, default=5_000_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.8)
    parser.add_argument("--gae-lambda", type=float, default=0.9)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=32)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.1)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    envs = make_state_env(args.env_id, args.num_envs, control_mode=args.control_mode)
    device = envs.device
    obs, _ = envs.reset(seed=args.seed)

    obs_dim = obs.shape[1]
    action_dim = envs.single_action_space.shape[0]
    print(
        f"ManiSkill3 State PPO | env={args.env_id} | ctrl={args.control_mode} | "
        f"num_envs={args.num_envs} | obs_dim={obs_dim} | act_dim={action_dim}",
        flush=True,
    )

    agent = StateActorCritic(obs_dim, action_dim).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    batch_size = args.num_envs * args.num_steps
    num_iterations = args.total_timesteps // batch_size
    minibatch_size = batch_size // args.num_minibatches

    obs_buf = torch.zeros((args.num_steps, args.num_envs, obs_dim), dtype=torch.float32, device=device)
    actions_buf = torch.zeros((args.num_steps, args.num_envs, action_dim), dtype=torch.float32, device=device)
    logprobs_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
    rewards_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
    dones_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)
    values_buf = torch.zeros((args.num_steps, args.num_envs), dtype=torch.float32, device=device)

    global_step = 0
    next_done = torch.zeros(args.num_envs, dtype=torch.float32, device=device)
    history = []
    best_end = -1.0
    best_once = -1.0
    best_state_dict = None
    t0 = time.perf_counter()

    for it in range(1, num_iterations + 1):
        lr_now = args.lr * max(0.05, 1.0 - (it - 1) / num_iterations)
        optimizer.param_groups[0]["lr"] = lr_now
        ep_success_once = []
        ep_success_end = []
        ep_returns = []

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_buf[step] = obs
            dones_buf[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(obs)
                values_buf[step] = value.flatten()
            actions_buf[step] = action
            logprobs_buf[step] = logprob

            next_obs, reward, terminations, truncations, infos = envs.step(torch.clamp(action, -1.0, 1.0))
            next_done = (terminations | truncations).float()
            rewards_buf[step] = reward.view(-1)

            if "final_info" in infos and "_final_observation" in infos:
                done_mask = infos["_final_observation"]
                if done_mask.any():
                    with torch.no_grad():
                        final_vals = agent.get_value(infos["final_observation"][done_mask]).view(-1)
                    rewards_buf[step, done_mask] += args.gamma * final_vals * truncations[done_mask].float()
                    ep_mask = infos["_final_info"]
                    if ep_mask.any():
                        ep_info = infos["final_info"]["episode"]
                        ep_success_once.extend(ep_info["success_once"][ep_mask].float().cpu().tolist())
                        ep_success_end.extend(ep_info["success_at_end"][ep_mask].float().cpu().tolist())
                        ep_returns.extend(ep_info["return"][ep_mask].float().cpu().tolist())

            obs = next_obs

        with torch.no_grad():
            next_value = agent.get_value(obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards_buf)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones_buf[t + 1]
                    nextvalues = values_buf[t + 1]
                delta = rewards_buf[t] + args.gamma * nextvalues * nextnonterminal - values_buf[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values_buf

        b_obs = obs_buf.reshape((-1, obs_dim))
        b_actions = actions_buf.reshape((-1, action_dim))
        b_logprobs = logprobs_buf.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values_buf.reshape(-1)

        b_inds = torch.randperm(batch_size, device=device)
        for _epoch in range(args.update_epochs):
            for start in range(0, batch_size, minibatch_size):
                mb_inds = b_inds[start : start + minibatch_size]
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()

                mb_adv = b_advantages[mb_inds]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                v_clipped = b_values[mb_inds] + torch.clamp(
                    newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef
                )
                v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                loss = pg_loss - args.ent_coef * entropy.mean() + args.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        elapsed = time.perf_counter() - t0
        sps = global_step / elapsed
        succ_once = (
            float(np.mean(ep_success_once)) * 100.0
            if ep_success_once
            else (history[-1]["success_once"] if history else 0.0)
        )
        succ_end = (
            float(np.mean(ep_success_end)) * 100.0
            if ep_success_end
            else (history[-1]["success_at_end"] if history else 0.0)
        )
        ret = float(np.mean(ep_returns)) if ep_returns else (history[-1]["mean_return"] if history else 0.0)
        if ep_success_end and (succ_end, succ_once) > (best_end, best_once):
            best_end = succ_end
            best_once = succ_once
            best_state_dict = {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()}
        history.append(
            {
                "step": global_step,
                "elapsed_s": round(elapsed, 1),
                "sps": round(sps, 0),
                "success_once": round(succ_once, 2),
                "success_at_end": round(succ_end, 2),
                "success_rate": round(succ_once, 2),
                "mean_return": round(ret, 2),
            }
        )
        if it % 10 == 0 or it == num_iterations:
            print(
                f"[it={it:3d}/{num_iterations} step={global_step:8d}] SPS={sps:6.0f} | "
                f"succ_once={succ_once:5.1f}% | succ_end={succ_end:5.1f}% | ret={ret:6.2f} | lr={lr_now:.2e} | {elapsed:5.1f}s",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t0
    train_avg_sps = global_step / train_wall_s

    if best_state_dict is not None:
        agent.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
        print(f"Restored best checkpoint: succ_end={best_end:.2f}%, succ_once={best_once:.2f}%", flush=True)

    ckpt_path = out_dir / "state_ppo_agent.pt"
    torch.save(
        {
            "model_state_dict": agent.state_dict(),
            "env_id": args.env_id,
            "control_mode": args.control_mode,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
        },
        ckpt_path,
    )
    (out_dir / "ppo_history.json").write_text(json.dumps(history, indent=2))
    envs.close()

    # Deterministic 16-env visual rollout evaluation (state_dict+rgb -> verified exact 42D state alignment)
    eval_env = gym.make(
        args.env_id,
        num_envs=16,
        obs_mode="state_dict+rgb",
        control_mode=args.control_mode,
        render_mode="rgb_array",
        sensor_configs=dict(width=128, height=128),
    )
    if isinstance(eval_env.action_space, gym.spaces.Dict):
        eval_env = FlattenActionSpaceWrapper(eval_env)
    eval_envs = ManiSkillVectorEnv(eval_env, auto_reset=True, ignore_terminations=True, record_metrics=True)

    agent.eval()
    obs, _ = eval_envs.reset(seed=999)
    frames = []
    saw_final_info = False
    eval_succ_once = torch.zeros(16, dtype=torch.bool, device=eval_envs.device)
    eval_succ_end = torch.zeros(16, dtype=torch.bool, device=eval_envs.device)
    with torch.no_grad():
        for _ in range(50):
            frames.append(tile_images(eval_envs.render().cpu().numpy(), nrows=4))
            flat_state = flatten_state_dict(dict(agent=obs["agent"], extra=obs["extra"]), use_torch=True)
            act = torch.clamp(agent.actor_mean(flat_state), -1.0, 1.0)
            obs, _, _term, _trunc, info = eval_envs.step(act)
            if "final_info" in info and "_final_info" in info and info["_final_info"].any():
                saw_final_info = True
                ep_info = info["final_info"]["episode"]
                eval_succ_once = ep_info["success_once"].bool()
                eval_succ_end = ep_info["success_at_end"].bool()
            elif not saw_final_info and "success" in info:
                step_succ = info["success"].bool()
                eval_succ_once |= step_succ
                eval_succ_end = step_succ
    eval_envs.close()
    images_to_video(frames, output_dir=str(out_dir), video_name="eval_state_ppo_16envs", fps=20)

    summary = {
        "env_id": args.env_id,
        "control_mode": args.control_mode,
        "num_envs": args.num_envs,
        "total_timesteps": global_step,
        "wall_s": round(train_wall_s, 1),
        "avg_sps": round(train_avg_sps, 1),
        "best_train_success_once_pct": round(best_once, 2),
        "best_train_success_at_end_pct": round(best_end, 2),
        "final_train_success_once_pct": history[-1]["success_once"],
        "final_train_success_at_end_pct": history[-1]["success_at_end"],
        "deterministic_eval_16env_success_once_pct": round(float(eval_succ_once.float().mean().item() * 100.0), 1),
        "deterministic_eval_16env_success_at_end_pct": round(float(eval_succ_end.float().mean().item() * 100.0), 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("=== State PPO Finished ===", summary, flush=True)


if __name__ == "__main__":
    main()

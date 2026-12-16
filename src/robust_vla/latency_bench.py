#!/usr/bin/env python3
"""Track B: Closed-Loop Latency & Flow-Matching Inference Optimization Harness.

Evaluates a trained SmolVLA checkpoint on LIBERO under:
  1. Flow Matching ODE denoising step compression (num_steps = 10, 5, 2, 1) & bf16/fp32 precision,
     recording exact GPU chunk inference latency (mean / p50 / p95 ms, Hz) and closed-loop success.
  2. Real-robot simulated closed-loop execution delay L in {0, 1, 2, 4} steps (0 / 50 / 100 / 200 ms @ 20 Hz),
     comparing 3 execution strategies:
       - sync_stall:     Robot stalls (zero delta) for L steps while waiting, then plays chunk[0:]
       - async_skip:     Triggers inference L steps early; plays previous chunk tail during compute,
                         then jumps cleanly to new_chunk[L:] (zero stall + latency compensation)
       - async_ensemble: Same zero-stall lookahead + exponential temporal blending over chunk transitions.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import prepare_canonical_observation, preprocess_observation
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedConfig
from lerobot.utils.constants import ACTION


def wilson_ci95(n_success: int, n_total: int) -> tuple[float, float]:
    if n_total == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = n_success / n_total
    denom = 1.0 + (z * z) / n_total
    center = (p + (z * z) / (2.0 * n_total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n_total)) / n_total)) / denom
    return (max(0.0, (center - margin) * 100.0), min(100.0, (center + margin) * 100.0))


def _unnormalize_chunk(chunk: torch.Tensor, postprocessor, env_postprocessor) -> np.ndarray:
    """Convert raw policy chunk (1, T, D) -> numpy (T, D) ready for env.step."""
    # Postprocess each step cleanly using the saved postprocessor pipeline
    steps = []
    for t in range(chunk.shape[1]):
        act = postprocessor(chunk[:, t, :])
        act_t = env_postprocessor({ACTION: act})
        steps.append(act_t[ACTION].to("cpu").numpy()[0])
    return np.stack(steps, axis=0)


def _predict_chunk(
    policy,
    obs_raw: dict,
    prepare_obs_fn,
    task_desc: str,
    env_preprocessor,
    preprocessor,
    postprocessor,
    env_postprocessor,
    use_bf16: bool,
) -> tuple[np.ndarray, float]:
    obs = prepare_obs_fn(obs_raw)
    obs["task"] = [task_desc]
    obs = env_preprocessor(obs)
    obs = preprocessor(obs)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        if use_bf16:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                chunk = policy.predict_action_chunk(obs)
        else:
            chunk = policy.predict_action_chunk(obs)
    torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0

    chunk_np = _unnormalize_chunk(chunk.float(), postprocessor, env_postprocessor)
    return chunk_np, infer_ms


def run_episode(
    env,
    policy,
    env_preprocessor,
    preprocessor,
    postprocessor,
    env_postprocessor,
    seed: int,
    n_action_steps: int,
    latency_steps: int,
    mode: Literal["sync_stall", "async_skip", "async_ensemble"],
    use_bf16: bool,
    ensemble_blend: int = 4,
    ensemble_k: float = 0.5,
) -> tuple[bool, int, list[float]]:
    policy.reset()
    obs, _ = env.reset(seed=seed)
    prepare_obs_fn = (
        prepare_canonical_observation
        if env.metadata.get("canonical_observations", False)
        else preprocess_observation
    )
    task_desc = list(env.call("task_description"))[0]
    max_steps = env.call("_max_episode_steps")[0]

    infer_times: list[float] = []
    cur_chunk: np.ndarray | None = None
    cur_idx = 0

    # Pending async chunk scheduled to arrive at step `pending_ready_step`
    pending_chunk: np.ndarray | None = None
    pending_ready_step: int = -1

    # Previous chunk kept for temporal ensembling during transitions
    prev_tail: np.ndarray | None = None
    blend_pos = 0

    stall_remaining = 0
    last_gripper = -1.0

    done = False
    success = False
    step = 0

    # Initial chunk at t=0
    cur_chunk, dt = _predict_chunk(
        policy, obs, prepare_obs_fn, task_desc, env_preprocessor, preprocessor, postprocessor, env_postprocessor, use_bf16
    )
    infer_times.append(dt)
    cur_idx = 0

    while step < max_steps and not done:
        if mode == "sync_stall":
            if stall_remaining > 0:
                # Robot stalls (zero EE delta, holds gripper) while waiting for VLA inference
                action_vec = np.zeros(7, dtype=np.float32)
                action_vec[6] = last_gripper
                stall_remaining -= 1
            else:
                if cur_idx >= n_action_steps:
                    # Trigger blocking inference; if latency_steps > 0, stall for L steps first
                    pending_chunk, dt = _predict_chunk(
                        policy, obs, prepare_obs_fn, task_desc, env_preprocessor, preprocessor, postprocessor, env_postprocessor, use_bf16
                    )
                    infer_times.append(dt)
                    if latency_steps > 0:
                        cur_chunk = pending_chunk
                        cur_idx = 0
                        stall_remaining = latency_steps - 1
                        action_vec = np.zeros(7, dtype=np.float32)
                        action_vec[6] = last_gripper
                    else:
                        cur_chunk = pending_chunk
                        cur_idx = 0
                        action_vec = cur_chunk[cur_idx]
                        cur_idx += 1
                else:
                    action_vec = cur_chunk[cur_idx]
                    cur_idx += 1

        else:  # async_skip or async_ensemble
            # 1. Check if a pending async inference finishes right now
            if pending_chunk is not None and step >= pending_ready_step:
                # Save remaining tail of previous chunk for smooth transition blending
                if mode == "async_ensemble" and cur_chunk is not None and cur_idx < len(cur_chunk):
                    prev_tail = cur_chunk[cur_idx : cur_idx + ensemble_blend].copy()
                    blend_pos = 0
                else:
                    prev_tail = None
                cur_chunk = pending_chunk
                # Skip the first `latency_steps` actions that correspond to compute time
                cur_idx = min(latency_steps, len(cur_chunk) - 1)
                pending_chunk = None
                pending_ready_step = -1

            # 2. Trigger next async inference `latency_steps` steps BEFORE current horizon ends
            steps_left_in_horizon = n_action_steps - (cur_idx - (latency_steps if step > n_action_steps else 0))
            need_trigger = (
                pending_chunk is None
                and cur_idx >= max(1, n_action_steps - latency_steps)
            )
            if need_trigger:
                new_chunk, dt = _predict_chunk(
                    policy, obs, prepare_obs_fn, task_desc, env_preprocessor, preprocessor, postprocessor, env_postprocessor, use_bf16
                )
                infer_times.append(dt)
                if latency_steps == 0:
                    if mode == "async_ensemble" and cur_chunk is not None and cur_idx < len(cur_chunk):
                        prev_tail = cur_chunk[cur_idx : cur_idx + ensemble_blend].copy()
                        blend_pos = 0
                    cur_chunk = new_chunk
                    cur_idx = 0
                else:
                    pending_chunk = new_chunk
                    pending_ready_step = step + latency_steps

            # 3. Pick action from current chunk (clamped safely within chunk length)
            safe_idx = min(cur_idx, len(cur_chunk) - 1)
            action_vec = cur_chunk[safe_idx].copy()
            if mode == "async_ensemble" and prev_tail is not None and blend_pos < len(prev_tail):
                # Exponentially decay weight of old tail from w_old -> 0 over `ensemble_blend` steps
                w_old = math.exp(-ensemble_k * (blend_pos + 1)) * 0.5
                action_vec[:6] = (1.0 - w_old) * action_vec[:6] + w_old * prev_tail[blend_pos, :6]
                blend_pos += 1
            cur_idx += 1

        last_gripper = float(action_vec[6])
        obs, reward, terminated, truncated, info = env.step(action_vec[None, :])
        step += 1
        if bool(reward[0] > 0.0):
            success = True
        if bool(terminated[0]) or bool(truncated[0]):
            done = True

    return success, step, infer_times


def main():
    parser = argparse.ArgumentParser(description="Closed-loop latency & denoising-step Pareto benchmark.")
    parser.add_argument("--policy-path", required=True)
    parser.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    parser.add_argument("--task-ids", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-episodes", type=int, default=4)
    parser.add_argument("--n-action-steps", type=int, default=10)
    parser.add_argument("--num-steps", type=int, default=10, help="Flow Matching ODE denoising steps")
    parser.add_argument("--latency-steps", type=int, default=0, help="Simulated delay in control steps (50ms/step @ 20Hz)")
    parser.add_argument("--mode", choices=["sync_stall", "async_skip", "async_ensemble"], default="sync_stall")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    policy_cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    policy_cfg.pretrained_path = args.policy_path
    policy_cfg.device = "cuda"
    policy_cfg.n_action_steps = args.n_action_steps
    if hasattr(policy_cfg, "num_steps"):
        policy_cfg.num_steps = args.num_steps

    # Build a single sample env to extract features & pre/post processors
    sample_env_cfg = LiberoEnvConfig(task=args.suites[0], task_ids=[args.task_ids[0]])
    policy = make_policy(cfg=policy_cfg, env_cfg=sample_env_cfg)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg, pretrained_path=args.policy_path
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=sample_env_cfg, policy_cfg=policy_cfg
    )

    all_infer_ms: list[float] = []
    suite_results = {}
    tot_succ, tot_ep = 0, 0
    t_start = time.perf_counter()

    for suite in args.suites:
        s_succ, s_ep = 0, 0
        for tid in args.task_ids:
            env_cfg = LiberoEnvConfig(task=suite, task_ids=[tid], init_states=True, hard_reset=True)
            envs = make_env(env_cfg, n_envs=1)
            env = envs[suite][tid]
            try:
                for ep in range(args.n_episodes):
                    ok, steps, times = run_episode(
                        env=env,
                        policy=policy,
                        env_preprocessor=env_preprocessor,
                        preprocessor=preprocessor,
                        postprocessor=postprocessor,
                        env_postprocessor=env_postprocessor,
                        seed=args.seed + ep,
                        n_action_steps=args.n_action_steps,
                        latency_steps=args.latency_steps,
                        mode=args.mode,
                        use_bf16=args.bf16,
                    )
                    s_succ += int(ok)
                    s_ep += 1
                    all_infer_ms.extend(times)
            finally:
                env.close()

        tot_succ += s_succ
        tot_ep += s_ep
        suite_results[suite] = {
            "n_success": s_succ,
            "n_episodes": s_ep,
            "success_rate": round(s_succ / s_ep * 100.0, 2) if s_ep else 0.0,
        }
        print(f"[{args.mode} | num_steps={args.num_steps} | bf16={args.bf16} | L={args.latency_steps}] {suite}: {s_succ}/{s_ep} ({suite_results[suite]['success_rate']:.1f}%)")

    # Skip first 3 warmup inferences for latency stats
    stable_ms = np.array(all_infer_ms[3:] if len(all_infer_ms) > 3 else all_infer_ms, dtype=np.float64)
    mean_ms = float(stable_ms.mean())
    p50_ms = float(np.percentile(stable_ms, 50))
    p95_ms = float(np.percentile(stable_ms, 95))
    chunk_hz = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    eff_action_hz = chunk_hz * args.n_action_steps

    lo, hi = wilson_ci95(tot_succ, tot_ep)
    result = {
        "policy_path": args.policy_path,
        "mode": args.mode,
        "num_steps": args.num_steps,
        "bf16": args.bf16,
        "n_action_steps": args.n_action_steps,
        "latency_steps": args.latency_steps,
        "latency_ms_sim": args.latency_steps * 50,
        "n_success": tot_succ,
        "n_episodes": tot_ep,
        "success_rate": round(tot_succ / tot_ep * 100.0, 2),
        "ci95": [round(lo, 2), round(hi, 2)],
        "infer_mean_ms": round(mean_ms, 2),
        "infer_p50_ms": round(p50_ms, 2),
        "infer_p95_ms": round(p95_ms, 2),
        "chunk_hz": round(chunk_hz, 2),
        "effective_action_hz": round(eff_action_hz, 1),
        "wall_s": round(time.perf_counter() - t_start, 1),
        "suites": suite_results,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(
        f"=== SUMMARY: success={result['success_rate']:.1f}% ({tot_succ}/{tot_ep}, CI95={result['ci95']}) | "
        f"infer={mean_ms:.1f}ms (p95={p95_ms:.1f}ms, {chunk_hz:.1f} chunk/s, {eff_action_hz:.0f} act/s) ==="
    )


if __name__ == "__main__":
    main()

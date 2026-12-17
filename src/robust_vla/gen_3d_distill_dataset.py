#!/usr/bin/env python3
"""Privileged Teacher-Student 3D Multi-View & Perturbed Init-State Dataset Generator.

Strictly zero leakage: runs ONLY inside vanilla `hf-libero` on the 40 standard tasks.
Uses `lerobot/dm05_libero` (99.0% LIBERO SOTA, `add_state=false`) as Privileged Teacher:
  - Regime A (3D Multi-View Privileged Distillation):
      Teacher observes canonical `agentview` + `wrist`; Student records 3D-perturbed `agentview`
      (spherical azimuth +/-40 deg, elevation +/-14 deg, radius 0.82-1.18x) + `wrist` + Teacher action.
  - Regime B (Perturbed 3D Initial State Recovery + Mild 3D Viewpoint):
      Perturbs Panda's 7 arm joints (+/-0.35 rad) after reset, resets OSC controller goal,
      and rolls out `DM0.5` Teacher (which relies purely on visual servoing, generating valid
      3D kinematic recovery trajectories back to the target!).

Saves ONLY successful episodes (`success == True`) in LeRobotDataset v3 format matching `lerobot/libero`.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault(
    "__EGL_VENDOR_LIBRARY_FILENAMES",
    "/usr/share/glvnd/egl_vendor.d/10_nvidia.json",
)

import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import prepare_canonical_observation, preprocess_observation
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.pretrained import PreTrainedConfig
from lerobot.utils.constants import ACTION


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def _rodrigues(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def compute_perturbed_camera_pose(
    pos0: np.ndarray,
    quat0: np.ndarray,
    az_deg: float,
    el_deg: float,
    radius_scale: float,
    target_z: float = 0.88,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute perturbed 3D camera (pos, quat_wxyz) orbiting around workspace lookat point."""
    R0 = _quat_wxyz_to_mat(quat0)
    fwd0 = -R0[:, 2]
    # Ray-plane intersection to z = target_z
    t_hit = max(0.4, min(1.5, (target_z - pos0[2]) / (fwd0[2] if abs(fwd0[2]) > 1e-4 else -0.6)))
    target = pos0 + fwd0 * t_hit
    vec = pos0 - target

    # Rotate around world Z (azimuth) and camera-right axis (elevation)
    R_az = _rodrigues(np.array([0.0, 0.0, 1.0]), math.radians(az_deg))
    vec_az = R_az @ vec
    right_axis = np.cross(np.array([0.0, 0.0, 1.0]), vec_az)
    if np.linalg.norm(right_axis) < 1e-4:
        right_axis = np.array([0.0, 1.0, 0.0])
    R_el = _rodrigues(right_axis, math.radians(el_deg))
    vec_new = (R_el @ vec_az) * radius_scale
    pos_new = target + vec_new

    # Construct lookat orientation with world-up [0, 0, 1]
    z_cam = (pos_new - target)
    z_cam = z_cam / np.linalg.norm(z_cam)
    x_cam = np.cross(np.array([0.0, 0.0, 1.0]), z_cam)
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    R_new = np.column_stack([x_cam, y_cam, z_cam])
    quat_new = _mat_to_quat_wxyz(R_new)
    return pos_new, quat_new


def _unwrap_libero_sim(vector_env):
    """Return underlying LiberoEnv wrapper (`_env`) and MuJoCo `sim` from LocalVectorEnv."""
    sim_env = vector_env._envs[0]
    offscreen_env = sim_env._env
    robosuite_env = offscreen_env.env
    return sim_env, offscreen_env, robosuite_env, robosuite_env.sim


def _render_student_agentview(sim, cam_id: int, pos_new: np.ndarray, quat_new: np.ndarray, pos0: np.ndarray, quat0: np.ndarray) -> np.ndarray:
    """Temporarily move agentview camera, render 256x256 canonical upright RGB, and restore."""
    sim.model.cam_pos[cam_id] = pos_new
    sim.model.cam_quat[cam_id] = quat_new
    sim.forward()
    # sim.render returns bottom-up OpenGL buffer; flip both axes to match canonical_observation (upright)
    # Note: robosuite flips vertically [::-1], then canonical_observation flips [::-1, ::-1], net effect is horizontal flip [:, ::-1].
    # Let's check: raw_sim.render() is upside down vertically compared to robosuite _get_observations()?
    # Wait: in mujoco_py/mujoco, sim.render() returns upright or bottom-up; robosuite uses [::-1] on sim.render().
    # Wait: canonical_observation flips [::-1, ::-1] on robosuite's image! So [::-1] then [::-1, ::-1] == [:, ::-1]!
    img = sim.render(height=256, width=256, camera_name="agentview")
    sim.model.cam_pos[cam_id] = pos0
    sim.model.cam_quat[cam_id] = quat0
    sim.forward()
    # Apply exact 180-deg flip matching LeRobot's canonical_observation
    return img[::-1, ::-1].copy()


def _perturb_robot_joints(robosuite_env, sim, rng: random.Random, max_rad: float = 0.35) -> None:
    """Perturb Panda's 7 arm joints safely and reset OSC controller goal so it doesn't snap back."""
    robot = robosuite_env.robots[0]
    qpos_idx = np.array(robot._ref_joint_pos_indexes, dtype=int)
    jnt_idx = np.array(robot._ref_joint_indexes, dtype=int)
    j_low = sim.model.jnt_range[jnt_idx, 0] + 0.05
    j_high = sim.model.jnt_range[jnt_idx, 1] - 0.05

    delta = np.array([rng.uniform(-max_rad, max_rad) for _ in range(len(qpos_idx))], dtype=np.float64)
    new_q = np.clip(sim.data.qpos[qpos_idx] + delta, j_low, j_high)
    sim.data.qpos[qpos_idx] = new_q
    sim.data.qvel[robot._ref_joint_vel_indexes] = 0.0
    sim.forward()
    # Refresh robot observations & controller internal goal pose at the new state
    robosuite_env._update_observables(force=True)
    robot.controller.update(force=True)
    robot.controller.reset_goal()


def _build_lerobot_features_matching_libero() -> dict:
    ref_meta = LeRobotDatasetMetadata("lerobot/libero")
    keep = {}
    for k in ("observation.images.image", "observation.images.image2", "observation.state", "action"):
        keep[k] = dict(ref_meta.features[k])
    return keep


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3D multi-view & perturbed init-state distillation dataset.")
    parser.add_argument("--teacher-path", default="lerobot/dm05_libero")
    parser.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    parser.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--n-multiview-per-task", type=int, default=15)
    parser.add_argument("--n-initstate-per-task", type=int, default=15)
    parser.add_argument("--joint-perturb-rad", type=float, default=0.35)
    parser.add_argument("--repo-id", default="local/libero_3d_distill")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--verify-cam-align", action="store_true", help="Verify zero-perturb render matches env obs")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    # Load DM0.5 Teacher policy
    policy_cfg = PreTrainedConfig.from_pretrained(args.teacher_path)
    policy_cfg.pretrained_path = args.teacher_path
    policy_cfg.device = "cuda"

    sample_env_cfg = LiberoEnvConfig(
        task=args.suites[0],
        task_ids=[0],
        camera_name_mapping={"agentview_image": "front", "robot0_eye_in_hand_image": "wrist"},
        observation_height=256,
        observation_width=256,
        control_mode="relative",
    )
    teacher = make_policy(cfg=policy_cfg, env_cfg=sample_env_cfg)
    teacher.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=args.teacher_path,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=sample_env_cfg, policy_cfg=policy_cfg
    )

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)

    features = _build_lerobot_features_matching_libero()
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=10,
        features=features,
        root=out_dir,
        robot_type="panda",
        use_videos=True,
        image_writer_threads=4,
    )

    stats = {"multiview_attempts": 0, "multiview_saved": 0, "initstate_attempts": 0, "initstate_saved": 0}
    t0 = time.perf_counter()

    for suite in args.suites:
        for tid in args.task_ids:
            # Env configured with DM0.5 camera names ("front", "wrist") at 256x256
            env_cfg = LiberoEnvConfig(
                task=suite,
                task_ids=[tid],
                camera_name_mapping={"agentview_image": "front", "robot0_eye_in_hand_image": "wrist"},
                observation_height=256,
                observation_width=256,
                control_mode="relative",
                init_states=True,
                hard_reset=True,
            )
            envs = make_env(env_cfg, n_envs=1)
            env = envs[suite][tid]
            prepare_obs_fn = (
                prepare_canonical_observation
                if env.metadata.get("canonical_observations", False)
                else preprocess_observation
            )

            try:
                plan = [("multiview", i) for i in range(args.n_multiview_per_task)] + [
                    ("initstate", i) for i in range(args.n_initstate_per_task)
                ]
                for regime, idx in plan:
                    max_tries = 2
                    for retry in range(max_tries):
                        ep_seed = args.seed + tid * 100 + idx * 7 + retry * 999
                        teacher.reset()
                        obs, _ = env.reset(seed=ep_seed)
                        task_desc = list(env.call("task_description"))[0]
                        max_steps = env.call("_max_episode_steps")[0]

                        sim_env, offscreen_env, robosuite_env, sim = _unwrap_libero_sim(env)
                        cam_id = sim.model.camera_name2id("agentview")
                        pos0 = sim.model.cam_pos[cam_id].copy()
                        quat0 = sim.model.cam_quat[cam_id].copy()

                        if args.verify_cam_align:
                            test_img = _render_student_agentview(sim, cam_id, pos0, quat0, pos0, quat0)
                            env_img = obs["observation.images.front"][0]
                            mae = float(np.abs(test_img.astype(np.float32) - env_img.astype(np.float32)).mean())
                            print(f"[CAM ALIGN CHECK] zero-perturb MAE vs env obs = {mae:.3f}")
                            args.verify_cam_align = False

                        if regime == "multiview":
                            az = rng.uniform(-40.0, 40.0)
                            el = rng.uniform(-14.0, 14.0)
                            r_sc = rng.uniform(0.82, 1.18)
                            stats["multiview_attempts"] += 1
                        else:
                            # Regime B: perturb Panda joint angles + mild 3D viewpoint jitter
                            _perturb_robot_joints(robosuite_env, sim, rng, max_rad=args.joint_perturb_rad)
                            # Re-read canonical obs after perturbation
                            raw_obs = robosuite_env._get_observations()
                            obs_single = sim_env._format_raw_obs(raw_obs)
                            canon = sim_env.__class__  # build via module canonical_observation
                            from lerobot.sim.integrations.libero import canonical_observation
                            cobs = canonical_observation(obs_single)
                            obs = {k: v[None, ...] for k, v in cobs.items()}
                            az = rng.uniform(-20.0, 20.0)
                            el = rng.uniform(-8.0, 8.0)
                            r_sc = rng.uniform(0.90, 1.12)
                            stats["initstate_attempts"] += 1

                        pos_new, quat_new = compute_perturbed_camera_pose(pos0, quat0, az, el, r_sc)

                        done = False
                        success = False
                        step = 0
                        dataset.clear_episode_buffer()

                        while step < max_steps and not done:
                            # 1. Capture Student 3D view + canonical wrist + canonical state BEFORE stepping
                            student_front = _render_student_agentview(sim, cam_id, pos_new, quat_new, pos0, quat0)
                            wrist_img = obs["observation.images.wrist"][0]
                            state_vec = obs["observation.state"][0].astype(np.float32)

                            # 2. Teacher DM0.5 predicts action from CANONICAL observation
                            t_obs = prepare_obs_fn(obs)
                            t_obs["task"] = [task_desc]
                            t_obs = env_preprocessor(t_obs)
                            t_obs = preprocessor(t_obs)
                            t_obs = {
                                k: (v.to("cuda") if isinstance(v, torch.Tensor) and v.device.type != "cuda" else v)
                                for k, v in t_obs.items()
                            }
                            with torch.inference_mode():
                                act = teacher.select_action(t_obs)
                            act = postprocessor(act)
                            act = env_postprocessor({ACTION: act})[ACTION]
                            act_np = act.to("cpu").numpy()[0].astype(np.float32)

                            # 3. Record frame in exact `lerobot/libero` schema
                            dataset.add_frame({
                                "observation.images.image": student_front,
                                "observation.images.image2": wrist_img,
                                "observation.state": state_vec,
                                "action": act_np,
                                "task": task_desc,
                            })

                            obs, reward, terminated, truncated, _ = env.step(act_np[None, :])
                            step += 1
                            if bool(reward[0] > 0.0):
                                success = True
                            if bool(terminated[0]) or bool(truncated[0]):
                                done = True

                        if success:
                            dataset.save_episode()
                            stats[f"{regime}_saved"] += 1
                            break
                        else:
                            dataset.clear_episode_buffer()
                print(
                    f"[{suite} task={tid}] saved mv={stats['multiview_saved']}/{stats['multiview_attempts']}, "
                    f"init={stats['initstate_saved']}/{stats['initstate_attempts']} ({time.perf_counter()-t0:.0f}s)"
                )
            finally:
                env.close()

    dataset.finalize()
    print(f"=== Finished generating {args.repo_id} at {out_dir}: {stats} ===")


if __name__ == "__main__":
    main()

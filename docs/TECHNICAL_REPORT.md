# Technical Report: Closing the Robustness, 3D Generalization, Latency & Hardware Efficiency Gaps in Lightweight VLAs

## 1. Motivation & Problem Statement

Recent Vision-Language-Action (VLA) foundation models such as `π0.5` (`97.8%` LIBERO ID, `90.0%` LIBERO-plus OOD) and `DM0.5` (`99.0%` ID, `85.2%` OOD) achieve strong manipulation robustness through multi-billion-parameter backbones and massive pretraining. Lightweight 450M VLAs (`SmolVLA`), by contrast, achieve `84.8%` on standard In-Distribution (ID) benchmarks when executed closed-loop (`n_action_steps=10`), yet drop **-61.9 pp** (`84.8% → 22.9%`) under 7-axis Out-of-Distribution (OOD) perturbations, and suffer from real-time latency stalls and CPU simulation bottlenecks.

This report documents an end-to-end engineering and research progression built non-invasively on **LeRobot (v0.7.1)**, **LIBERO**, **LIBERO-plus**, and **ManiSkill3 (SAPIEN GPU PhysX)** on **2× NVIDIA A800 (80 GB PCIe)** GPUs.

---

## 2. Experimental Protocol & Zero-Leakage Guarantees

- **Training Dataset (Base)**: `lerobot/libero` (v3.0 MP4+Parquet, `1,693` demos, `273,465` frames, `40` tasks, dual 256×256 cameras `agentview` + `wrist`, 8-dim EEF state, 7-dim relative delta action + gripper), decoded with `torchcodec` (`data_s ≈ 0.002s`).
- **Standard ID Evaluation**: 4 suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) × 10 tasks × 10 episodes = **400 episodes**, `--seed=42`, `--env.init_states=true`, `--env.hard_reset=true`, `--eval.batch_size=1`, reported with exact **95% Wilson confidence intervals**.
- **7-Axis OOD Evaluation (`LIBERO-plus`)**: Isolated in a dedicated conda environment (`lerobot-libero-plus`) with separate `LIBERO_CONFIG_PATH`. Stratified manifest (`configs/libero_plus_stratified_420.json`, `seed=42`): **4 suites × 7 axes × 15 variants = 420 unique variants** (60 variants per perturbation axis across difficulty levels 1–5).
- **Zero Test Leakage**: Neither `paraphrases.py` / `paraphrases_v2.py` nor `gen_3d_distill_dataset.py` reads any `LIBERO-plus` prompt templates, test assets, or camera coordinates. All Stage 3 3D rollouts run strictly inside vanilla `hf-libero`.

---

## 3. Finding 1: Closed-Loop Replanning (`n_action_steps=50` → `10`)

Simply reducing `--policy.n_action_steps` from `50 → 10` on the vanilla 50k checkpoint (`0` retraining) raises Standard LIBERO ID accuracy from **74.5% (298/400) → 84.8% (339/400)** (+10.3 pp, non-overlapping 95% Wilson CI `[70.0%, 78.5%]` vs `[80.9%, 87.9%]`), driven by eliminating 2.5-second blind open-loop drift on `libero_object` (`72% → 91%`) and `libero_10` (`59% → 71%`).

---

## 4. Finding 2: Iterative Robustness Escalation (`V1` → `V2-Fast` → `V2-Data`)

### Stage A — `Robust-V1`: 4-Axis Online Post-Training (`22.9% → 44.0%` OOD, `88.0%` ID)
Using `MultiAxisRobustAugmenter` (`src/robust_vla/augmentations.py`) hooked cleanly into `_preprocess_dataset_batch`, 20k DDP steps (`train_expert_only=True`, `clean_sample_prob=0.20`) nearly doubled OOD performance (`22.9% → 44.0%`), improving every axis (`Sensor Noise 0.0% → 31.7%`, `Camera Viewpoints 0.0% → 30.0%`, `Background 53.3% → 80.0%`). However, `V1` diagnostics revealed four remaining structural bottlenecks:
1. **Sensor Noise Subtypes**: `zoom_blur = 0.0%` and `gaussian_blur = 17.4%` (`V1` lacked radial zoom blur and capped `sigma=3.0`).
2. **Frozen VLM + Short Tokenizer**: `train_expert_only=True` and `tokenizer_max_length=48` bottlenecked conversational / multi-clause `Language Instructions` (`35.0%`).
3. **2D Homography Ceiling**: 2D image affine/perspective cannot synthesize real 3D parallax (`Camera Viewpoints = 30.0%`).
4. **Absolute 6D EEF Shortcut**: Even with 20% training pose dropout, the `NormalizerProcessorStep` injected unmasked absolute EEF coordinates at test time, locking `Robot Initial States` at `6.7%`.

### SOTA OOD Validation: Why `DM0.5` (`add_state=false`) Hits `86.7%` on `Robot Initial States`
We evaluated both SOTA baselines on the exact same frozen 420-variant OOD manifest:
- **`π0.5`** (`lerobot/pi05_libero_finetuned`): **90.0% (378/420)** (`Objects 90.0%`, `Viewpoints 75.0%`, `Init States 85.0%`, `Language 86.7%`, `Light 100.0%`, `Background 96.7%`, `Sensor Noise 96.7%`).
- **`DM0.5`** (`lerobot/dm05_libero`, configured with `add_state=false` / zero proprioception): **85.2% (358/420)** (`Objects 85.0%`, `Viewpoints 65.0%`, **`Init States 86.7%`**, `Language 95.0%`, `Light 96.7%`, `Background 98.3%`, `Sensor Noise 70.0%`).
The fact that `DM0.5` achieves **86.7% on `Robot Initial States`** without proprioceptive EEF coordinates empirically validates our hypothesis that absolute EEF pose serves as a spurious shortcut under perturbed robot starting poses.

### Stage B — `Robust-V2-Fast`: Architecture + Preprocessor + Extreme 4-Axis Fixes (`44.0% → 55.0%` OOD)
Implemented in `src/robust_vla/train_robust.py`, `src/robust_vla/paraphrases_v2.py`, and `configs/robust_aug_v2.json` (`10k` steps @ `BS=64/GPU`, `lr=4.5e-5`, `393M` unfrozen params):
1. **Unfrozen End-to-End VLM + Vision Encoder** (`freeze_vision_encoder=false`, `train_expert_only=false`) + **`tokenizer_max_length=128`** + `paraphrase_task_v2()` (5 linguistic styles: conversational, passive, step-by-step, spatial, concise): `Language` jumped **`35.0% → 51.7%`** (+16.7 pp).
2. **Targeted Sensor & Lighting Augmentations**: GPU radial `_zoom_blur_single` (`1.12–1.48×`), wide `_gaussian_blur_single` ($\sigma \in [0.8, 7.5]$), extreme `_gamma_exposure_single` ($\gamma \in [0.42, 2.25]$), and `15%` main-camera occlusion/dropout: **`Sensor Noise` surged `31.7% → 76.7%` (+45.0 pp, exceeding `DM0.5`'s `70.0%`)** and **`Light Conditions` reached `88.3%`** (+15.0 pp).
3. **Train/Eval Consistent 6D EEF Pose Masking**: Modifying BOTH `NormalizerProcessorStep.stats` and `_tensor_stats` (`mean[:6]=0.0, std[:6]=1e6`, preserving 2D gripper dims `6:8` across `.to()` and saved safetensors) lifted **`Robot Initial States` `6.7% → 18.3%`** (2.7×).

### Stage C — `Robust-V2-Data`: Privileged Teacher 3D Multi-View & Kinematic Recovery Distillation (`55.0% → 63.3%` OOD, `91.2%` ID)
To break the 2D-augmentation ceiling on 3D camera extrinsics and out-of-distribution kinematic states, `src/robust_vla/gen_3d_distill_dataset.py` uses `DM0.5` (`99.0%` ID SOTA) as a **Privileged Visual Teacher** inside vanilla `hf-libero`:
- **Camera Geometry Alignment**: Accounting for `canonical_observation(..., flip_images=True)` (180° rotation), zero-perturbation rendering verified **`MAE = 0.002` (out of 255)** against official env observations.
- **Regime A (3D Multi-View Privileged Distillation)**: Teacher acts from canonical `agentview` + `wrist`; Student records spherically perturbed `agentview` (azimuth $\pm 40^\circ$, elevation $\pm 14^\circ$, radius $0.82\text{--}1.18\times$). Saved **479 / 488 attempts (98.2%)**.
- **Regime B (Perturbed 3D Initial State Kinematic Recovery)**: Perturbs all 7 Panda arm joints ($\pm 0.35$ rad), resets OSC goals, and records `DM0.5` Teacher closed-loop visual recovery under mild viewpoint jitter ($\pm 20^\circ$ az, $\pm 8^\circ$ el). Saved **336 / 730 attempts (46.0%)**.
- **Merged Dataset (`libero_v2_merged`)**: Merged `lerobot/libero` + 8 distillation shards (`815` new successful episodes, `130,136` frames) into **`2,508` episodes / `403,601` frames** (`40` tasks, verified with `torchcodec`).
- **Results (`8k` steps @ `BS=64/GPU`, `lr=3.0e-5`, `clean_sample_prob=0.22`)**:
  - **Camera Viewpoints**: `41.7% → 78.3%` (**+36.6 pp over V2-Fast, +78.3 pp over Baseline**, surpassing both `π0.5` `75.0%` and `DM0.5` `65.0%`).
  - **Robot Initial States**: `18.3% → 31.7%` (**9.6× over Baseline**).
  - **Background Textures**: recovered `50.0% → 70.0%`.
  - **Overall LIBERO-plus 420-Variant OOD**: **`63.3%` (`266/420`, CI95 `[58.6%, 67.8%]`)** (+40.4 pp / **2.77×** over Baseline; Level-5 hardest variants **`54.3%`**, 4.9× over Baseline).
  - **Standard LIBERO 4-Suite ID**: jumped to a project-best **`91.2%` (`365/400`)** (`libero_spatial 91.0%`, `libero_object 97.0%`, `libero_goal 91.0%`, `libero_10 86.0%`).

---

## 5. Finding 3: Flow-Matching Speedup & Async Latency Mitigation (Track B)

1. **ODE Step Compression (`BF16`)**: `10 → 1` Euler step compresses chunk inference **`121.7 ms → 32.7 ms` (3.72×, `30.6 chunk/s` / `306 act/s`)**, fitting cleanly inside a 50 ms (20 Hz) control loop while keeping `77.5%` closed-loop success.
2. **Async Lookahead + Temporal Ensembling**: Under `100–200 ms` execution latency, `sync_stall` falls to `73.8%`, whereas `async_skip` and `async_ensemble` sustain **`85.0%–88.8%` (+11.2 to +15.0 pp)**.

---

## 6. Stage 4: Eliminating the CPU Sim Bottleneck with GPU-Parallel `ManiSkill3`

Profiling `lerobot-eval` on LIBERO revealed why single-process MuJoCo+EGL simulation left A800 power low (`~70–100 W`, `<25%` SM util): CPU physics stepping (`robosuite`) + Python IPC serialized every frame. Note that A800 (Ampere compute, no RT Cores) cannot run Isaac Lab RTX tiled RGB cameras, whereas **ManiSkill3 (SAPIEN GPU PhysX + Vulkan rasterizer)** executes both physics and RGB rendering natively on A800:

| Metric (`PickCube-v1` on 1× A800 80GB) | 64 Envs | 256 Envs | 512 Envs | 1,024 Envs |
|---|---:|---:|---:|---:|
| **`obs_mode="state"` Throughput** | 1,869.2 FPS | 6,521.7 FPS | 11,725.9 FPS | **19,907.8 FPS** (`86.0%` util, `1.97 GB`) |
| **`obs_mode="rgb"` (`128×128`) Throughput** | 1,582.3 FPS | 4,362.4 FPS | 5,885.2 FPS | **7,760.4 FPS** (`92.8%` util, `153.8 W`, `3.14 GB`) |

- **Privileged Teacher -> Visual Distillation (`train_state_ppo.py` + `export_to_lerobot.py`)**:
  - Initial single-view RGB PPO with 7D `pd_ee_delta_pose` reached only `return=10.66` / `0.0%` grasp success at 2.5M steps due to unconstrained gripper rotation and missing truncation bootstrapping (`ignore_terminations=False`).
  - Switching to **2048-env GPU State PPO** (`pd_ee_delta_pos`, `ignore_terminations=True` with `final_observation` bootstrapping, linear LR annealing, best-ckpt restore) ran at **`21,056.2 SPS`** (`4.997M` steps in **`237.3s`**), hitting `92.53%` train `success_once` and **`100.0%` (16/16)** deterministic visual eval (`eval_state_ppo_16envs.mp4`).
  - Exporting `obs_mode="state_dict+rgb"` across 64 parallel GPU envs collected **120 successful `128×128` RGB + `29D` proprio + `4D` action trajectories in `12.12s` (`9.9 eps/s`)**, converted cleanly into a `6,000`-frame **`LeRobotDataset v3.0`** verified with `torchcodec`.

---

## 7. Key Engineering & Hardware Maximization Lessons

1. **Dual-A800 DDP Batch & Parallelism**: `BS=64/GPU` (`global=128`, `--num_workers=12`) drove both A800s to **98–100% compute utilization, ~72 GB VRAM, and ~300–329 W** (`data_s=0.002s`); `BS=96/GPU` exceeded 79.25 GB VRAM (`79.21 GiB` OOM). Scaling LIBERO/LIBERO-plus evaluation to **16 workers (8/GPU)** for SmolVLA cut 400-ep ID eval to `~7 min` and 420-variant OOD eval to `~17–18 min`, while **3 workers/GPU (`~62 GB` load peak)** maximized throughput for 20 GB-footprint `DM0.5` without OOM.
2. **`NormalizerProcessorStep.to()` Silent Overwrite**: In LeRobot, `NormalizerProcessorStep.to(device)` rebuilds `_tensor_stats` from numpy `self.stats`. Modifying `_tensor_stats` alone gets wiped during device transfer; patching both `step.stats` and `step._tensor_stats` ensures saved safetensors retain `mean[:6]=0, std[:6]=1e6`.
3. **`lerobot/libero` v3 Metadata Staging for `merge_datasets`**: Early Hub v3 exports (`lerobot/libero`) cache `.mp4` files with `0444` permissions and omit `meta/episodes/{chunk_index,file_index}` and `tasks` columns required by `aggregate_metadata`. A symlinked staging directory + writable `shutil.copy` wrapper inside `scripts/merge_libero_3d_dataset.py` resolves `merge_datasets` cleanly without mutating the HF cache or upstream `lerobot`.
4. **Headless Multi-GPU EGL/Vulkan & `libjpeg` Isolation**: Resolved NVIDIA headless EGL via `10_nvidia.json` + `MUJOCO_EGL_DEVICE_ID`, Vulkan via `nvidia_icd.json`, and `LIBERO-plus` `libtiff`/`libjpeg` symbol collision via `LD_PRELOAD=$CONDA_PREFIX/lib/libjpeg.so.8` plus NumPy 2.0 compatibility patches.

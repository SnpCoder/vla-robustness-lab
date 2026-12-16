# Technical Report: Diagnosing and Bridging the Robustness & Latency Gaps in Lightweight VLAs

## 1. Motivation & Problem Statement

Recent Vision-Language-Action (VLA) foundation models such as `π0.5` (97.8% in our reproduction) and `DM0.5` (99.0%) have essentially saturated the standard **LIBERO** manipulation benchmark. However, deploying VLAs onto physical robots exposes two severe gaps that standard In-Distribution (ID) benchmarks hide:

1. **Multi-Axis OOD Generalization Collapse**: Under camera extrinsics shifts, lighting/texture changes, sensor degradation (blur/fog/noise), paraphrased natural language instructions, and non-canonical robot initial poses, standard SFT policies suffer catastrophic failure.
2. **Closed-Loop Real-Time Latency**: Executing long open-loop action horizons (`n_action_steps=50`, i.e., 2.5 seconds blind at 20 Hz) causes severe compounding drift on precision and long-horizon tasks, while increasing replanning frequency (`n_action_steps=10`) increases inference load and exposes synchronous controllers to stop-and-go latency stalls.

This project builds a fully reproducible, non-invasive experimentation suite on top of **LeRobot v0.7.1** using a **450M lightweight VLA (`SmolVLA`)** trained on **2× NVIDIA A800 (80 GB)** GPUs.

---

## 2. Experimental Protocol & Reproducibility Guarantees

- **Training Dataset**: `lerobot/libero` (v3.0 MP4+Parquet, 1,693 demos, 273,465 frames, 40 tasks, dual 256×256 cameras `agentview` + `wrist`, 8-dim EEF state, 7-dim relative delta action + gripper), decoded with `torchcodec` (`data_s ≈ 0.002s`, zero IO bottleneck).
- **Standard ID Evaluation**: 4 suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`) × 10 tasks × 10 episodes = **400 episodes**, `--seed=42`, `--env.init_states=true`, `--env.hard_reset=true`, `--eval.batch_size=1`, reported with exact **95% Wilson confidence intervals**.
- **7-Axis OOD Evaluation (`LIBERO-plus`)**: Isolated in a dedicated conda environment (`lerobot-libero-plus`) with isolated `LIBERO_CONFIG_PATH`. To obtain statistically tight CIs across all 7 perturbation dimensions within practical compute budgets, we froze a stratified manifest (`configs/libero_plus_stratified_420.json`, `seed=42`): **4 suites × 7 axes × 15 variants = 420 unique variants** (60 variants per perturbation axis, balanced across difficulty levels 1–5).
- **Zero Test Leakage**: All online language paraphrases in `src/robust_vla/paraphrases.py` are generated purely from the 40 canonical `lerobot/libero` strings using general English verb/noun/preposition synonyms, without inspecting `LIBERO-plus` test prompts.

---

## 3. Finding 1: Closed-Loop Replanning Frequency (`n_action_steps=50` → `10`)

Training `SmolVLA` for 50k steps on 2×A800 DDP (`effective_batch_size=128`, `bf16`, `lr=1.5e-4`, cosine decay to `2.5e-6`, final loss `0.056`) yielded **74.5% (298/400)** with the default `n_action_steps=50`. Failure analysis revealed that precision-grasping (`libero_object` Task 7: `milk`, 10%) and two-object long-horizon tasks (`libero_10`, 59%) suffered from open-loop drift during 2.5-second blind execution windows.

Simply reducing `--policy.n_action_steps` from `50 → 10` on the **exact same 50k checkpoint (zero retraining)** jumped overall success from **74.5% → 84.8% (+10.3 pp)** with non-overlapping 95% Wilson CIs (`[70.0%, 78.5%]` vs `[80.9%, 87.9%]`):
- `libero_object`: `72.0%` → **`91.0%`** (+19.0 pp; Task 7 `milk` jumped `10% → 70%`)
- `libero_10`: `59.0%` → **`71.0%`** (+12.0 pp)
- Cost: only +25.7% episode wall time (`6.10s → 7.67s/ep`).

---

## 4. Finding 2: 7-Axis OOD Diagnosis & 4-Axis Robust Post-Training

Evaluating the strong `84.8%` baseline on `LIBERO-plus` exposed a **-61.9 pp collapse (84.8% → 22.9%)**, pinpointing four root causes:
1. **Sensor Noise (0.0%)**: Zero exposure to blur, fog, or imaging noise during SFT.
2. **Camera Viewpoints (0.0%)**: Severe overfitting to fixed third-person camera extrinsics.
3. **Robot Initial States (3.3%)**: Shortcut learning on fixed demo starting EEF coordinates instead of visual servoing.
4. **Language Instructions (13.3%)**: With `train_expert_only=True`, the Action Expert memorized exact token positions of the 40 fixed training strings despite the frozen SmolVLM2 backbone encoding rich semantics.

### Method: Non-Invasive 4-Axis Online Robust Post-Training (`Robust-V1`)

We implemented `MultiAxisRobustAugmenter` (`src/robust_vla/augmentations.py`) hooked cleanly into `_preprocess_dataset_batch` (leaving upstream `lerobot/` untouched and saved checkpoints 100% vanilla-compatible). Starting from the 50k checkpoint, we fine-tuned for **20,000 steps** on 2×A800 (`lr=8e-5`, warmup 500, cosine decay to `2.5e-6`, `clean_sample_prob=0.20` to anchor ID accuracy):
- **Axis 1 (Visual/Sensor)**: ColorJitter + directional lighting gradients + random sensor corruption (Gaussian blur, directional motion blur, smooth low-frequency fog, Gaussian noise, downscale blur) + small distractor color patches.
- **Axis 2 (Camera Viewpoint)**: Physics-aware geometric jitter — stronger `RandomAffine` (±12°, ±10% shift, 0.85–1.15× scale) + `RandomPerspective` (0.18) on the third-person camera (`image`), lighter jitter (±5°, ±4%) on the rigidly mounted wrist camera (`image2`).
- **Axis 3 (Language)**: Online compositional paraphrasing (`p=0.75`), forcing the Action Expert cross-attention to generalize over SmolVLM2's semantic embeddings.
- **Axis 4 (Proprioception)**: Gaussian pose noise (`p=0.55`) and **20% EEF Pose Dropout** (zeroing dims `0:6` while preserving gripper `6:8`), forcing closed-loop visual servoing.

### Results & Honest Bottleneck Analysis

- **ID Accuracy Improved Rather Than Degraded**: `84.8% → 88.0%` (**+3.2 pp**; `libero_spatial` 92%, `libero_object` 97%), showing strong anti-overfitting regularization.
- **OOD Nearly Doubled (+92% Relative)**: `22.9% (96/420) → 44.0% (185/420)` (**+21.1 pp**), with **gains across all 7 axes**, all 4 suites, and **3.0× improvement on hardest Level-5 perturbations** (`11.1% → 33.3%`):
  - `Sensor Noise`: `0.0% → 31.7%` (+31.7 pp)
  - `Camera Viewpoints`: `0.0% → 30.0%` (+30.0 pp)
  - `Background Textures`: `53.3% → 80.0%` (+26.7 pp)
  - `Language Instructions`: `13.3% → 35.0%` (+21.7 pp)
  - `Light Conditions`: `53.3% → 73.3%` (+20.0 pp)
  - `Objects Layout`: `36.7% → 51.7%` (+15.0 pp)
  - `Robot Initial States`: `3.3% → 6.7%` (+3.4 pp)
- **Why `Robot Initial States` Remains the Hardest Remaining Bottleneck (6.7%)**: Image augmentation + state dropout can break shortcut memorization, *but cannot synthesize out-of-distribution 3D kinematic recovery trajectories* (e.g., when the arm starts far to the side or rotated, the dataset contains zero demonstration actions guiding the arm back to the table center). Solving `Robot Initial States` fundamentally requires **3D trajectory-level data expansion** such as **Sim-DAgger / motion-planned recovery rollouts** or **online RL post-training** — a clear, principled next step for V2.

---

## 5. Finding 3: Flow-Matching Speedup & Closed-Loop Latency Mitigation (Track B)

1. **Denoising-Step Pareto**: Compressing Flow Matching ODE integration from `10 → 1` Euler step cuts chunk inference latency by **3.72×** (`121.7 ms → 32.7 ms`, `p95=35.1 ms`, `30.6 chunk/s`), fitting comfortably inside a 50 ms (20 Hz) control period while retaining `77.5%` closed-loop success (vs `86.2%` at 10 steps).
2. **Latency Compensation**: Under 100–200 ms simulated inference delay, naive synchronous blocking (`sync_stall`) drops to `73.8%` due to stop-and-go pauses and stale actions. **Async Lookahead Chunking (`async_skip`)** (triggering inference $L$ steps early and indexing `new_chunk[L:]` on arrival) and **Async + Exponential Temporal Ensembling (`async_ensemble`)** eliminate stalls completely, sustaining **85.0%–88.8%** (**+11.2 to +15.0 pp over Sync Blocking**).

---

## 6. Key Engineering Lessons & Sim2Real Transfer Checklist

### Systems Issues Diagnosed & Resolved During This Project
1. **Headless Multi-GPU EGL Rendering**: System Mesa ICD attempted `/dev/dri/renderD129` (`Permission denied`); resolved cleanly via `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json` + matching `MUJOCO_EGL_DEVICE_ID`.
2. **CUDA 13 / `torchcodec` Runtime Linking**: Non-interactive shells missed `libnvrtc.so.13`; solved cleanly in `scripts/env.sh` via explicit `nvidia/cu13/lib` and `torch/lib` `LD_LIBRARY_PATH`.
3. **`LIBERO-plus` Environment Isolation & `libjpeg` Symbol Collision**: Isolated `LIBERO-plus` in a separate conda env + `LIBERO_CONFIG_PATH`; diagnosed `libtiff.so.6` vs pip-bundled `libjpeg` (`jpeg12_write_raw_data`) collision and fixed via `LD_PRELOAD=$CONDA_PREFIX/lib/libjpeg.so.8`; patched 3 upstream NumPy 2.0 / 360×360 bugs (`np.fromstring → np.frombuffer`, `np.float_ → np.float64`, dynamic `plasma_fractal` power-of-2 mapsize).

### What Changes When Deploying This Pipeline to a Real Robotic Arm?
1. **Camera Extrinsics & Calibration Drift**: Real tabletop cameras shift slightly every day; our third-person affine/perspective augmentation directly mitigates minor calibration drift, while wrist-camera visual servoing handles final grasp alignment.
2. **Real-Time Control Loop & Action Smoothing**: Real arms cannot execute raw high-jitter deltas safely; our `async_skip` + `async_ensemble` chunk stitching + velocity/workspace safety clipping (`ProcessorStep`) prevents jerky torque spikes under 50–150 ms inference latency.
3. **Real-World Initial Pose & Recovery**: Combine 50–100 teleoperated clean demos with **20–30 recovery/DAgger episodes** starting from diverse arm poses and near-failure states to close the `Robot Initial States` gap identified in Section 4.

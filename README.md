# VLA Robustness Lab: Systematic Diagnosis, Multi-Axis Post-Training & Low-Latency Closed-Loop Execution

An end-to-end **Embodied AI / Vision-Language-Action (VLA)** engineering and research project built on **LeRobot (v0.7.1)**, **LIBERO**, and **LIBERO-plus** on 2× NVIDIA A800 (80 GB) GPUs.

> **Core Thesis**: Modern VLAs achieve 85%–99% on standard In-Distribution (ID) manipulation benchmarks, yet collapse catastrophically under real-world perturbations and deployment latency. We systematically diagnose a 450M lightweight VLA (`SmolVLA`) across **400 ID episodes**, **420 stratified 7-axis OOD variants**, and **1,120 closed-loop latency episodes**, then close the gap through (1) closed-loop replanning frequency optimization, (2) non-invasive 4-axis robust post-training, and (3) Flow-Matching step compression + async lookahead temporal ensembling.

---

## Key Quantitative Results

### 1. Standard LIBERO 4-Suite Benchmark (400 Episodes, `seed=42`, `hard_reset=true`)

| Model / Configuration | Spatial | Object | Goal | Long (`libero_10`) | **Overall** | 95% Wilson CI |
|---|---:|---:|---:|---:|---:|---:|
| `SmolVLA 50k` (default `n_action_steps=50`) | 85.0% | 72.0% | 82.0% | 59.0% | **74.5%** | [70.0%, 78.5%] |
| `SmolVLA 50k` (closed-loop `n_action_steps=10`) | 87.0% | 91.0% | 90.0% | 71.0% | **84.8%** (+10.3 pp) | [80.9%, 87.9%] |
| **`SmolVLA Robust-V1` (Ours, 4-Axis Post-Trained, `n=10`)** | **92.0%** | **97.0%** | **90.0%** | **73.0%** | **88.0%** (**+13.5 pp**) | **[84.4%, 90.8%]** |
| `Pi0.5` (`lerobot/pi05_libero_finetuned`, SOTA Ref) | 99.0% | 100.0% | 95.0% | 97.0% | **97.8%** | [95.8%, 98.8%] |
| `DM0.5` (`lerobot/dm05_libero`, SOTA Ref) | 100.0% | 100.0% | 97.0% | 99.0% | **99.0%** | [97.5%, 99.6%] |

![Standard LIBERO 4-Suite Comparison](docs/assets/fig1_libero_id_comparison.png)

### 2. LIBERO-plus 7-Axis OOD Robustness (420 Stratified Variants, 60 per Axis, Zero Test Leakage)

Standard SFT `SmolVLA` drops **-61.9 pp** from ID (`84.8%`) to 7-axis OOD (`22.9%`), completely collapsing on `Sensor Noise` (`0.0%`), `Camera Viewpoints` (`0.0%`), `Robot Initial States` (`3.3%`), and `Language Paraphrasing` (`13.3%`). After 20k steps of **4-axis robust post-training** (`Robust-V1`), **every single axis improves** with **+21.1 pp overall gain (+92% relative)** while simultaneously improving clean ID accuracy by +3.2 pp:

| Perturbation Axis | `SmolVLA 50k` Baseline | **`SmolVLA Robust-V1` (Ours)** | Net Gain |
|---|---:|---:|---:|
| **Sensor Noise** (blur/fog/noise) | 0.0% (0/60) | **31.7%** (19/60) | **+31.7 pp** |
| **Camera Viewpoints** (extrinsics/FOV) | 0.0% (0/60) | **30.0%** (18/60) | **+30.0 pp** |
| **Background Textures** | 53.3% (32/60) | **80.0%** (48/60) | **+26.7 pp** |
| **Language Instructions** (LLM paraphrase) | 13.3% (8/60) | **35.0%** (21/60) | **+21.7 pp** |
| **Light Conditions** | 53.3% (32/60) | **73.3%** (44/60) | **+20.0 pp** |
| **Objects Layout** (clutter/shift) | 36.7% (22/60) | **51.7%** (31/60) | **+15.0 pp** |
| **Robot Initial States** | 3.3% (2/60) | **6.7%** (4/60) | **+3.4 pp** (2.0×) |
| **Overall (420 OOD Variants)** | **22.9%** [19.1%, 27.1%] | **44.0%** [39.4%, 48.8%] | **+21.1 pp (+92% rel.)** |
| Hardest Difficulty (Level 5, 81 variants) | 11.1% (9/81) | **33.3%** (27/81) | **+22.2 pp (3.0×)** |

![LIBERO-plus 7-Axis OOD Radar Chart](docs/assets/fig2_libero_plus_7axis_radar.png)

### 3. Real-Time Inference & Closed-Loop Latency Stress Test (Track B, 1,120 Episodes)

- **Flow Matching ODE Step Compression (`BF16` on A800)**:
  - `steps=10`: **86.2%** (69/80), `121.7 ms` (`p95=126.6 ms`, `8.2 chunk/s`, `82 act/s`)
  - `steps=5`: **77.5%** (62/80), `70.6 ms` (`14.2 chunk/s`, **1.72× speedup**)
  - `steps=2`: **77.5%** (62/80), `42.9 ms` (`23.3 chunk/s`, **2.84× speedup**)
  - `steps=1`: **77.5%** (62/80), **`32.7 ms`** (`p95=35.1 ms`, **`30.6 chunk/s` / `306 act/s`**, **3.72× speedup**, fits inside a single 50 ms 20 Hz control tick!)
- **Simulated Real-Robot Execution Latency (@ 20 Hz, `num_steps=5`, `bf16`, 80 eps/setting)**:

| Simulated Latency | Sync Blocking (`sync_stall`) | Async Lookahead (`async_skip`) | Async + Temporal Ensemble (`async_ensemble`) | Best Async Gain |
|---|---:|---:|---:|---:|
| **50 ms** (`L=1`) | 81.2% | 81.2% | **85.0%** | **+3.8 pp** |
| **100 ms** (`L=2`) | 73.8% | **85.0%** | **85.0%** | **+11.2 pp** |
| **200 ms** (`L=4`) | 73.8% | **88.8%** | **85.0%** | **+15.0 pp** |

![Flow-Matching Pareto & Closed-Loop Latency Stress Test](docs/assets/fig3_latency_pareto.png)

---

## Repository Structure

```text
vla-robustness-lab/
├── configs/
│   ├── libero_40_tasks.json               # Canonical 40 LIBERO task strings
│   ├── libero_plus_stratified_420.json    # Frozen 420-variant 7-axis OOD manifest (seed=42)
│   └── robust_aug_v1.json                 # 4-axis online robustness augmentation hyperparameters
├── src/robust_vla/
│   ├── augmentations.py                   # GPU-accelerated 4-axis online robustness augmenter
│   ├── paraphrases.py                     # Zero-leakage compositional language paraphraser
│   ├── train_robust.py                    # Non-invasive LeRobot DDP training wrapper
│   └── latency_bench.py                   # Flow-matching Pareto & async latency stress harness
├── scripts/
│   ├── env.sh / env_libero_plus.sh        # Isolated vanilla LIBERO & LIBERO-plus EGL environments
│   ├── train_smolvla_libero_ddp.sh        # 2xA800 BF16 DDP baseline training (50k steps)
│   ├── train_smolvla_robust_ddp.sh        # 2xA800 BF16 DDP 4-axis robust post-training (20k steps)
│   ├── eval_libero_suite.sh               # Reproducible LIBERO 4-suite evaluator
│   ├── eval_libero_plus_multi.sh          # Frozen-manifest LIBERO-plus 7-axis evaluator
│   └── run_track_b1_pareto.sh / b2_*.sh   # Track B Pareto & latency stress runners
├── analysis/
│   ├── build_libero_plus_manifest.py      # Stratified 7-axis OOD benchmark builder
│   ├── summarize_eval.py                  # Wilson CI95 report & failed-video index generator
│   ├── summarize_libero_plus.py           # 7-axis / suite / difficulty OOD aggregator
│   └── plot_figures.py                    # High-DPI publication figure generator
└── docs/
    ├── TECHNICAL_REPORT.md                # Full methodology, failure taxonomy & Sim2Real analysis
    └── assets/                            # Generated figures (fig1, fig2, fig3)
```

---

## Quick Reproduction

```bash
# 1. Baseline 2xA800 DDP training (50k steps, effective batch 128, BF16)
bash scripts/train_smolvla_libero_ddp.sh

# 2. 4-Axis Robust Post-Training from 50k checkpoint (20k steps, BF16)
bash scripts/train_smolvla_robust_ddp.sh

# 3. Standard LIBERO 4-Suite Evaluation (400 episodes, seed=42)
bash scripts/eval_libero_suite.sh outputs/smolvla_libero_robust_v1_20k/checkpoints/020000/pretrained_model \
  libero_spatial,libero_object eval_robust_v1_gpu0 0 10 --policy.n_action_steps=10

# 4. Frozen 420-Variant LIBERO-plus 7-Axis OOD Evaluation (isolated conda env)
bash scripts/eval_libero_plus_multi.sh outputs/smolvla_libero_robust_v1_20k/checkpoints/020000/pretrained_model \
  configs/libero_plus_stratified_420.json eval_lp_robust_v1 0 libero_spatial,libero_object --policy.n_action_steps=10

# 5. Track B: Flow-Matching Denoising Pareto & Closed-Loop Latency Stress Test
bash scripts/run_track_b1_pareto.sh
bash scripts/run_track_b2_latency.sh

# 6. Regenerate all figures
source scripts/env.sh && python analysis/plot_figures.py
```

See [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) for deep failure-mode analysis, engineering lessons (NVIDIA EGL headless rendering, `libjpeg` symbol isolation, NumPy 2.0 `LIBERO-plus` compatibility), and our **Sim2Real Deployment Checklist**.

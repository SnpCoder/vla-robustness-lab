# VLA Robustness Lab：轻量级 VLA 的多轴 OOD 鲁棒性诊断、后训练、3D 蒸馏与全 GPU 并行仿真管线

本项目是一个基于 **LeRobot (v0.7.1)**、**LIBERO**、**LIBERO-plus** 与 **ManiSkill3 (SAPIEN GPU PhysX)** 的端到端**具身智能 / 视觉-语言-动作（VLA）**工程与研究项目，全部实验在 **2× NVIDIA A800 (80 GB PCIe)** 服务器上完成。

> **核心结论**：轻量级 450M 参数 VLA（`SmolVLA`）在闭环重规划（`n_action_steps=10`）下，标准分布内（ID）操作任务成功率可达 `84.8%`，但在 7 轴分布外（OOD）扰动下会灾难性暴跌至 **`22.9%`**（传感器噪点 `0.0%`、相机视角 `0.0%`、机械臂初始位姿 `3.3%`）。通过本项目设计的两阶段迭代增强（**`Robust-V1` → `Robust-V2-Fast` → `Robust-V2-Data`**），我们在零测试集泄漏前提下将 7 轴 OOD 鲁棒性大幅提升 **+40.4 pp（`22.9% → 63.3%`，2.77×）**，同时将标准 LIBERO ID 成功率推升至项目新高 **`91.2%`（+6.4 pp）**——其中 **相机视角鲁棒性达到 `78.3%`**，反超 3B–8B 参数级的 SOTA 模型 `π0.5`（`75.0%`）与 `DM0.5`（`65.0%`）。此外，我们通过 Flow-Matching 步数压缩与异步前瞻时序集成（200 ms 延迟下成功率 `88.8%`）解决了闭环推理卡顿问题，并构建了 **ManiSkill3** 全 GPU 并行强化学习与视觉蒸馏管线（单卡 A800 达 **`19,908` state FPS / `7,760` RGB FPS**，2048 环境 PPO 仅用 `237s` 达到 **`100.0%`** 确定性评测成功率，并在 `12.1s` 内导出 `120` 条标准 `LeRobotDataset v3.0` 轨迹）。

---

## 核心量化实验结果

### 1. 标准 LIBERO 4-Suite 分布内（ID）基准测试（400 集，`seed=42`，`hard_reset=true`）

| 模型 / 配置 | Spatial | Object | Goal | Long (`libero_10`) | **总计 (Overall)** | 95% Wilson CI |
|---|---:|---:|---:|---:|---:|---:|
| `SmolVLA 50k`（默认 `n_action_steps=50`） | 85.0% | 72.0% | 82.0% | 59.0% | **74.5%** | [70.0%, 78.5%] |
| `SmolVLA 50k`（闭环 `n_action_steps=10`） | 87.0% | 91.0% | 90.0% | 71.0% | **84.8%** (+10.3 pp) | [80.9%, 87.9%] |
| `SmolVLA Robust-V1`（4 轴在线增强，`n=10`） | 92.0% | 97.0% | 90.0% | 73.0% | **88.0%** (+13.5 pp) | [84.4%, 90.8%] |
| `SmolVLA Robust-V2-Fast`（全解冻 + EEF 遮蔽，`n=10`） | 86.0% | 85.0% | 87.0% | 80.0% | **84.5%** (+10.0 pp) | [80.6%, 87.7%] |
| **`SmolVLA Robust-V2-Data`（Ours，3D 蒸馏，`n=10`）** | **91.0%** | **97.0%** | **91.0%** | **86.0%** | **91.2%** (**+16.7 pp**) | **[88.1%, 93.6%]** |
| `π0.5`（`lerobot/pi05_libero_finetuned`，SOTA 参考） | 99.0% | 100.0% | 95.0% | 97.0% | **97.8%** | [95.8%, 98.8%] |
| `DM0.5`（`lerobot/dm05_libero`，SOTA 参考） | 100.0% | 100.0% | 97.0% | 99.0% | **99.0%** | [97.5%, 99.6%] |

![标准 LIBERO 4-Suite 对比](docs/assets/fig1_libero_id_comparison.png)

### 2. LIBERO-plus 7 轴分布外（OOD）鲁棒性评测（420 分层变体，每轴 60 集，零测试泄漏）

基于冻结分层测试清单 [`configs/libero_plus_stratified_420.json`](configs/libero_plus_stratified_420.json) 完成全部自研模型与 SOTA 标杆 `π0.5`（`90.0%`）、`DM0.5`（`85.2%`，`add_state=false`）的同台评测：

| 扰动维度 (Axis) | `SmolVLA 50k` 基线 | `Robust-V1` | `Robust-V2-Fast` | **`Robust-V2-Data` (Ours)** | `DM0.5` (参考) | `π0.5` (参考) |
|---|---:|---:|---:|---:|---:|---:|
| **Objects Layout（物体布局/杂物）** | 36.7% | 51.7% | 58.3% | **60.0%** (+23.3 pp) | 85.0% | 90.0% |
| **Camera Viewpoints（相机视角）** | 0.0% | 30.0% | 41.7% | **78.3%** (**+78.3 pp**) | 65.0% | 75.0% |
| **Robot Initial States（机械臂初始位姿）** | 3.3% | 6.7% | 18.3% | **31.7%** (+28.4 pp, **9.6×**) | 86.7% | 85.0% |
| **Language Instructions（语言指令改写）** | 13.3% | 35.0% | **51.7%** | **51.7%** (+38.4 pp) | 95.0% | 86.7% |
| **Light Conditions（光照变化）** | 53.3% | 73.3% | **88.3%** | 81.7% (+28.4 pp) | 96.7% | 100.0% |
| **Background Textures（背景纹理）** | 53.3% | **80.0%** | 50.0% | 70.0% (+16.7 pp) | 98.3% | 96.7% |
| **Sensor Noise（传感器噪点/模糊）** | 0.0% | 31.7% | **76.7%** | 70.0% (+70.0 pp) | 70.0% | 96.7% |
| **总计（420 个 OOD 变体）** | **22.9%** | **44.0%** | **55.0%** | **63.3%** (**+40.4 pp / 2.77×**) | **85.2%** | **90.0%** |
| 最高难度（Level 5，81 个变体） | 11.1% | 33.3% | 44.4% | **54.3%** (**4.9×**) | 75.3% | — |

核心发现：
- **`Robust-V2-Fast`**（`10k` 步 @ `BS=64/GPU`，全解冻 Vision+VLM+Expert 共 `393M` 参数，`tokenizer_max_length=128`，5 风格 V2 指令改写，径向 `zoom_blur`，宽幅 `gaussian_blur` $\sigma \le 7.5$，极端 Gamma 曝光，主相机随机遮挡，以及 `Normalizer` 层 6D 末端位姿遮蔽）：将 `Sensor Noise` 从 `31.7%` 拉升至 **`76.7%`**（超越 `DM0.5` 的 `70.0%`），`Language` 升至 `51.7%`，`Init States` 升至 `18.3%`。
- **`Robust-V2-Data`**（`8k` 步 @ `BS=64/GPU` 基于 `libero_v2_merged` 续训，数据集由原版 `lerobot/libero` 与特权教师 `DM0.5` 生成的 **815 条 3D 多视角及关节扰动恢复轨迹** 合并而成）：将 **`Camera Viewpoints` 推升至 `78.3%`**（超越 `π0.5` 的 `75.0%` 与 `DM0.5` 的 `65.0%`），**`Robot Initial States` 达 `31.7%`**，同时将标准 ID 成功率提升至项目新高 **`91.2%`**。

![LIBERO-plus 7 轴 OOD 雷达图](docs/assets/fig2_libero_plus_7axis_radar.png)

### 3. 实时推理加速与闭环延迟抗压测试（Track B，1,120 集）

- **Flow Matching ODE 去噪步数压缩（A800 `BF16`）**：
  - `steps=10`：成功率 **86.2%**（69/80），单块耗时 `121.7 ms`（`p95=126.6 ms`，`8.2 chunk/s`）
  - `steps=1`：成功率 **77.5%**（62/80），单块耗时 **`32.7 ms`**（`p95=35.1 ms`，**`30.6 chunk/s` / `306 act/s`**，**3.72× 加速**，可完整塞入 20 Hz / 50 ms 的真机控制周期）
- **模拟真机执行延迟压测（20 Hz，`num_steps=5`，`bf16`，每组 80 集）**：

| 模拟推理延迟 | 同步阻塞 (`sync_stall`) | 异步前瞻 (`async_skip`) | 异步 + 时序集成 (`async_ensemble`) | 异步净收益 |
|---|---:|---:|---:|---:|
| **50 ms** (`L=1`) | 81.2% | 81.2% | **85.0%** | **+3.8 pp** |
| **100 ms** (`L=2`) | 73.8% | **85.0%** | **85.0%** | **+11.2 pp** |
| **200 ms** (`L=4`) | 73.8% | **88.8%** | **85.0%** | **+15.0 pp** |

![Flow-Matching 帕累托与延迟抗压测试](docs/assets/fig3_latency_pareto.png)

### 4. Stage 4：ManiSkill3 全 GPU 并行仿真、RL 教师与轨迹导出

针对 CPU 端 MuJoCo/LIBERO 单进程利用率低的问题，我们在缺少硬件 RT Core 的 A800 上选用 **GPU PhysX + Vulkan 光栅化** 的 `ManiSkill3`：
- **单卡 A800 扩展性测试（`PickCube-v1`，64→1,024 并行环境）**：
  - `obs_mode="state"`：**`19,907.8 FPS`** @ 1,024 环境（`86.0%` GPU 利用率，`1.97 GB` 显存）
  - `obs_mode="rgb"`（`128×128` Vulkan）：**`7,760.4 FPS`** @ 1,024 环境（`92.8%` GPU 利用率，`153.8 W` 峰值，`3.14 GB` 显存）
- **2048-Env 特权 State PPO 教师**：`pd_ee_delta_pos` 控制下仅用 **`237.3s`** 完成 ~500 万步训练（均速 **`21,056.2 SPS`**），训练峰值 `92.53%`，**16-env 确定性可视化评测达 `100.0%`（16/16）**。
- **GPU 并行视觉蒸馏导出 → `LeRobotDataset v3.0`**：在 64 并行环境中耗时 **`12.12s`（9.9 episodes/sec）** 采集 120 条成功 `128×128` RGB + `29D` 本体状态 + `4D` 动作轨迹，并无损转换为 `6,000` 帧标准 `LeRobotDataset v3.0`。

![ManiSkill3 GPU 扩展性与 2048-Env PPO](docs/assets/fig4_maniskill3_gpu_scaling.png)

---

## 仓库目录结构

```text
vla-robustness-lab/
├── configs/
│   ├── libero_40_tasks.json               # 标准 LIBERO 40 个任务原始指令
│   ├── libero_plus_stratified_420.json    # 冻结的 420-variant 7 轴分层 OOD 清单 (seed=42)
│   ├── robust_aug_v1.json                 # V1 4 轴在线增强超参数
│   ├── robust_aug_v2.json                 # V2-Fast 配置（Zoom Blur、宽幅模糊、Gamma、主相机遮挡、EEF 遮蔽）
│   └── robust_aug_v2_data.json            # V2-Data 适配真实 3D 多视角数据集的均衡配置
├── src/robust_vla/
│   ├── augmentations.py                   # GPU 加速 4 轴在线鲁棒增强器（V1 + V2）
│   ├── paraphrases.py / paraphrases_v2.py # 零测试泄漏组合式 & 5 风格指令改写器
│   ├── train_robust.py                    # 非侵入式 DDP 训练入口 + Tokenizer/Normalizer 补丁
│   ├── gen_3d_distill_dataset.py          # DM0.5 特权教师 3D 多视角与关节扰动恢复数据生成器
│   └── latency_bench.py                   # Flow-Matching 帕累托与异步延迟压测框架
├── maniskill3_gpu/
│   ├── bench_throughput.py                # 单卡 A800 64..1024 环境 State & RGB 吞吐基准
│   ├── train_visual_ppo.py                # 单卡 Visual PPO 基线
│   ├── train_state_ppo.py                 # 2048-env GPU State PPO 教师（21k SPS，100% 评测）
│   ├── export_to_lerobot.py               # 64-env GPU 教师→RGB+本体蒸馏轨迹导出器
│   └── convert_to_lerobot_v3.py           # 标准 LeRobotDataset v3.0 MP4+Parquet 转换脚本
├── scripts/
│   ├── env.sh / env_libero_plus.sh / env_maniskill3.sh
│   ├── train_smolvla_robust_ddp.sh / *_v2_fast.sh / *_v2_data.sh
│   ├── eval_libero_parallel.sh / eval_libero_plus_parallel.sh   # 6–16 worker 多卡并行评测脚本
│   ├── run_gen_3d_dataset.sh / merge_libero_3d_dataset.py       # 双卡 6-worker 3D 数据生成与合并
│   └── run_maniskill3_stage4.sh                                 # Stage 4 端到端一键脚本
├── analysis/
│   ├── build_libero_plus_manifest.py / summarize_eval.py / summarize_libero_plus.py
│   └── plot_figures.py                    # 论文级图表生成脚本 fig1..fig4
└── docs/
    ├── TECHNICAL_REPORT.md                # 完整技术报告、V1->V2->V2-Data 消融与 Sim2Real 清单
    ├── assets/                            # 生成的图表资产 (fig1..fig4)
    └── reports/                           # 全部归档 CSV/MD/JSON 评测报告
```

---

## 快速复现指令

```bash
# 1. V2-Fast 鲁棒后训练（基于 V1，2xA800 BS=64/GPU，10k steps）
bash scripts/train_smolvla_robust_v2_fast.sh

# 2. 双卡 6-worker 生成 DM0.5 3D 多视角与初始状态恢复数据集并合并
bash scripts/run_gen_3d_dataset.sh

# 3. V2-Data 后训练（基于合并后的 40.3 万帧 3D 数据集，2xA800 BS=64/GPU，8k steps）
bash scripts/train_smolvla_robust_v2_data.sh

# 4. 16-Worker 并行评测标准 LIBERO ID (400集) 与 LIBERO-plus OOD (420变体)
bash scripts/eval_libero_parallel.sh outputs/smolvla_libero_robust_v2_data_8k/checkpoints/008000/pretrained_model \
  eval_v2_data_id 8 10 --policy.n_action_steps=10
bash scripts/eval_libero_plus_parallel.sh outputs/smolvla_libero_robust_v2_data_8k/checkpoints/008000/pretrained_model \
  configs/libero_plus_stratified_420.json eval_lp_v2_data_n10 8 --policy.n_action_steps=10

# 5. ManiSkill3 全 GPU 并行 RL 训练与视觉蒸馏导出
bash scripts/run_maniskill3_stage4.sh

# 6. 重新生成全部 4 张图表
source scripts/env.sh && python analysis/plot_figures.py
```

详细的方法论推导、踩坑记录与真机迁移清单请参阅 [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)。

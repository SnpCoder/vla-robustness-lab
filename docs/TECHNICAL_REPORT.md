# 技术报告：诊断并弥合轻量级 VLA 的鲁棒性、3D 泛化、推理延迟与硬件效率鸿沟

## 1. 研究动机与核心问题

近年来，`π0.5`（在本项目复现中达 `97.8%` LIBERO ID、`90.0%` LIBERO-plus OOD）和 `DM0.5`（`99.0%` ID、`85.2%` OOD）等具身大模型凭借数十亿参数与海量预训练，基本饱和了标准 **LIBERO** 基准测试。然而，轻量级 450M 参数 VLA（`SmolVLA`）在闭环执行（`n_action_steps=10`）下虽能在标准分布内（ID）任务中取得 `84.8%` 的成功率，但在面临真实世界的 7 轴分布外（OOD）扰动时会发生 **-61.9 pp** 的断崖式下跌（`84.8% → 22.9%`），同时受限于实时推理延迟卡顿与 CPU 物理仿真瓶颈。

本报告系统记录了我们在 **2× NVIDIA A800 (80 GB PCIe)** 上，基于 **LeRobot (v0.7.1)**、**LIBERO**、**LIBERO-plus** 与 **ManiSkill3 (SAPIEN GPU PhysX)** 构建的无侵入式诊断、增强与全 GPU 并行验证体系。

---

## 2. 实验协议与零测试泄漏保证

- **基础训练数据集**：`lerobot/libero`（v3.0 MP4+Parquet，`1,693` 条演示、`273,465` 帧、`40` 个任务，双目 `256×256` 相机 `agentview` + `wrist`，8 维 EEF 本体状态，7 维相对增量动作），采用 `torchcodec` 解码（`data_s ≈ 0.002s`）。
- **标准 ID 评测**：4 个套件（`libero_spatial`、`libero_object`、`libero_goal`、`libero_10`）× 10 任务 × 10 集 = **400 集**，`--seed=42`、`--env.init_states=true`、`--env.hard_reset=true`、`--eval.batch_size=1`，统计精确 **95% Wilson 置信区间**。
- **7 轴 OOD 评测（`LIBERO-plus`）**：完全隔离在独立 conda 环境（`lerobot-libero-plus`）与独立 `LIBERO_CONFIG_PATH` 中。冻结分层清单（`configs/libero_plus_stratified_420.json`，`seed=42`）：**4 套件 × 7 轴 × 15 变体 = 420 个独立变体**（每个扰动轴 60 个变体，均匀覆盖难度 Level 1–5）。
- **严格零测试泄漏**：`paraphrases.py` / `paraphrases_v2.py` 与 `gen_3d_distill_dataset.py` 均**不读取**任何 `LIBERO-plus` 的提示词模板、测试资产或相机坐标；Stage 3 的所有 3D 轨迹生成均严格在原生 `hf-libero` 内完成。

---

## 3. 发现一：闭环重规划频率（`n_action_steps=50` → `10`）

仅在原版 50k 权重上将推理执行步长 `--policy.n_action_steps` 从 `50` 降至 `10`（**零重训**），即可将标准 LIBERO ID 成功率从 **74.5% (298/400) 提升至 84.8% (339/400)**（+10.3 pp，95% Wilson CI `[70.0%, 78.5%]` 与 `[80.9%, 87.9%]` 无重叠），消除了长达 2.5 秒盲执行窗口在 `libero_object`（`72% → 91%`）与 `libero_10`（`59% → 71%`）上的累积漂移。

---

## 4. 发现二：三阶段鲁棒性演进（`V1` → `V2-Fast` → `V2-Data`）

### 阶段 A — `Robust-V1`：4 轴在线后训练（OOD `22.9% → 44.0%`，ID `88.0%`）
通过 `MultiAxisRobustAugmenter`（`src/robust_vla/augmentations.py`）Hook 进 `_preprocess_dataset_batch` 进行 20k 步 DDP 微调（`train_expert_only=True`，`clean_sample_prob=0.20`），OOD 总成功率翻倍（`22.9% → 44.0%`），7 个维度全线提升。但诊断定位出四大遗留瓶颈：
1. **传感器噪点子项失衡**：`zoom_blur = 0.0%`、`gaussian_blur = 17.4%`（V1 缺少径向变焦模糊且高斯核上限过小 $\sigma \le 3.0$）。
2. **冻结 VLM 与短分词器**：`train_expert_only=True` 且 `tokenizer_max_length=48` 限制了口语化/长难句指令泛化（`Language = 35.0%`）。
3. **2D 仿射变换天花板**：2D 图像裁剪/透视无法合成真实的 3D 视差（`Camera Viewpoints = 30.0%`）。
4. **绝对 6D EEF 坐标捷径**：即便训练时加入 20% 状态 Dropout，推理期 `NormalizerProcessorStep` 仍注入未遮蔽的绝对 EEF 坐标，导致 `Robot Initial States` 停留在 `6.7%`。

### SOTA 对照验证：为何 `DM0.5`（`add_state=false`）在初始位姿轴高达 `86.7%`
我们在同一份 420-variant OOD 清单上评测了两大 SOTA 标杆：
- **`π0.5`**（`lerobot/pi05_libero_finetuned`）：**90.0% (378/420)**（`Objects 90.0%`、`Viewpoints 75.0%`、`Init States 85.0%`、`Language 86.7%`、`Light 100.0%`、`Background 96.7%`、`Sensor Noise 96.7%`）。
- **`DM0.5`**（`lerobot/dm05_libero`，配置为 `add_state=false` 禁用本体状态）：**85.2% (358/420)**（`Objects 85.0%`、`Viewpoints 65.0%`、**`Init States 86.7%`**、`Language 95.0%`、`Light 96.7%`、`Background 98.3%`、`Sensor Noise 70.0%`）。
`DM0.5` 在完全不输入本体坐标的情况下在 `Robot Initial States` 取得 **86.7%**，直接印证了“消除绝对 EEF 坐标捷径、迫使策略纯靠视觉伺服”的科学有效性。

### 阶段 B — `Robust-V2-Fast`：全解冻 + Preprocessor 修复 + 极端 4 轴增强（OOD `44.0% → 55.0%`）
基于 `src/robust_vla/train_robust.py`、`paraphrases_v2.py` 与 `configs/robust_aug_v2.json`（`10k` 步 @ `BS=64/GPU`，`lr=4.5e-5`，解冻 `393M` 参数）：
1. **端到端解冻 + 128 长度分词器**：`freeze_vision_encoder=false`、`train_expert_only=false`、`tokenizer_max_length=128` 配合 5 风格指令改写，将 `Language` 从 **`35.0%` 提升至 `51.7%`**（+16.7 pp）。
2. **针对性传感器与光照增强**：新增 GPU 径向 `_zoom_blur_single`（`1.12–1.48×`）、宽幅 `_gaussian_blur_single`（$\sigma \in [0.8, 7.5]$）、极端 `_gamma_exposure_single`（$\gamma \in [0.42, 2.25]$）与 `15%` 主相机随机遮挡：**`Sensor Noise` 飙升 `31.7% → 76.7%`（+45.0 pp，超越 `DM0.5` 的 `70.0%`）**，`Light Conditions` 达 `88.3%`。
3. **训练/评测一致的 6D EEF 遮蔽**：同步修改 `NormalizerProcessorStep.stats` 与 `_tensor_stats`（`mean[:6]=0.0, std[:6]=1e6`，保留 2D 夹爪维 `6:8`），将 **`Robot Initial States` 从 `6.7%` 提升至 `18.3%`**（2.7×）。

### 阶段 C — `Robust-V2-Data`：特权教师 3D 多视角与关节扰动恢复蒸馏（OOD `55.0% → 63.3%`，ID `91.2%`）
为突破 2D 增强的几何天花板，`src/robust_vla/gen_3d_distill_dataset.py` 以 `DM0.5`（99.0% ID SOTA）作为**特权视觉教师**在原生 `hf-libero` 中采集蒸馏数据：
- **相机几何对齐**：对齐 `canonical_observation(..., flip_images=True)` 的 180° 旋转，零扰动渲染与环境观测对比 **`MAE = 0.002`（0–255 像素域）**。
- **Regime A（3D 多视角特权蒸馏）**：教师观察标准 `agentview` + `wrist`，学生记录球面 3D 扰动视角（方位角 $\pm 40^\circ$、仰角 $\pm 14^\circ$、半径 $0.82\text{--}1.18\times$），成功保存 **479 / 488 次尝试（98.2%）**。
- **Regime B（3D 扰动初始状态恢复）**：随机扰动 Panda 7 轴关节角（$\pm 0.35$ rad）并重置 OSC 控制器目标，记录 `DM0.5` 教师的闭环视觉恢复轨迹，成功保存 **336 / 730 次尝试（46.0%）**。
- **合并数据集（`libero_v2_merged`）**：将 `lerobot/libero` 与 8 份蒸馏分片（`815` 条新轨迹、`130,136` 帧）归并为 **`2,508` 集 / `403,601` 帧**（40 个任务）。
- **最终收益（`8k` 步 @ `BS=64/GPU`，`lr=3.0e-5`，`clean_sample_prob=0.22`）**：
  - **Camera Viewpoints**：`41.7% → 78.3%`（**反超 `π0.5` 75.0% 与 `DM0.5` 65.0%**）。
  - **Robot Initial States**：`18.3% → 31.7%`（**基线的 9.6×**）。
  - **Background Textures**：从 `50.0%` 恢复至 `70.0%`。
  - **总 OOD（420 变体）**：**`63.3%`（266/420，CI95 `[58.6%, 67.8%]`）**（相比基线 +40.4 pp / **2.77×**；Level-5 最难变体 **`54.3%`**，4.9×）。
  - **标准 LIBERO ID（400 集）**：跃升至项目最高 **`91.2%`（365/400）**（`spatial 91.0%`、`object 97.0%`、`goal 91.0%`、`libero_10 86.0%`）。

---

## 5. 发现三：Flow-Matching 推理加速与异步抗延迟控制（Track B）

1. **ODE 步数压缩（`BF16`）**：Euler 积分步数从 `10 → 1` 将单块推理耗时压缩 **3.72×**（`121.7 ms → 32.7 ms`，`p95=35.1 ms`，`30.6 chunk/s`），满足 20 Hz（50 ms）控制周期且保持 `77.5%` 闭环成功率。
2. **异步前瞻 + 时序集成**：在 `100–200 ms` 模拟延迟下，同步阻塞（`sync_stall`）跌至 `73.8%`，而 `async_skip` 与 `async_ensemble` 稳定维持在 **`85.0%–88.8%`（+11.2 至 +15.0 pp）**。

---

## 6. Stage 4：ManiSkill3 全 GPU 并行仿真与 RL 蒸馏

CPU 端 `robosuite` 物理步进与 Python IPC 限制了 A800 的利用率；同时 A800 缺乏硬件 RT Core 无法原生运行 Isaac Lab RTX 光追相机，而 **ManiSkill3（GPU PhysX + Vulkan 光栅化）** 可在 A800 上实现全链路 GPU 并行：

| 指标（`PickCube-v1`，单卡 A800 80GB） | 64 环境 | 256 环境 | 512 环境 | 1,024 环境 |
|---|---:|---:|---:|---:|
| **`obs_mode="state"` 吞吐** | 1,869.2 FPS | 6,521.7 FPS | 11,725.9 FPS | **19,907.8 FPS**（`86.0%` util，`1.97 GB`） |
| **`obs_mode="rgb"`（`128×128`）吞吐** | 1,582.3 FPS | 4,362.4 FPS | 5,885.2 FPS | **7,760.4 FPS**（`92.8%` util，`153.8 W`，`3.14 GB`） |

- **2048-Env State PPO 教师**：改用 4D `pd_ee_delta_pos` 控制 + `ignore_terminations=True` 截断值自举 + 线性学习率衰减后，在 **`237.3s`** 内跑完 ~500 万步（**`21,056.2 SPS`**），训练峰值 `92.53%`，**16-env 确定性可视化评测达 `100.0%`**。
- **GPU 并行视觉导出**：在 64 并行环境中耗时 **`12.12s`（9.9 eps/s）** 采集 120 条 `128×128` RGB + 29D 本体状态 + 4D 动作成功轨迹，转换为 `6,000` 帧标准 **`LeRobotDataset v3.0`**。

---

## 7. 关键工程优化与真机迁移（Sim2Real）清单

1. **双卡 A800 极限压榨**：`BS=64/GPU`（global `128`，`--num_workers=12`）使双卡稳定运行在 **98%–100% 算力利用率、~72 GB 显存、~300–329 W 功耗**；16-worker（8/GPU）并行评测将 400 集 ID 评测压缩至 `~7 min`、420 变体 OOD 压缩至 `~17 min`。
2. **`NormalizerProcessorStep.to()` 覆盖陷阱**：LeRobot 在将预处理器迁移到 GPU 时会用 numpy `self.stats` 重建 `_tensor_stats`。`train_robust.py` 同步修改 `step.stats` 与 `step._tensor_stats`，确保保存的 safetensors 权重在评测时严格生效。
3. **`lerobot/libero` v3 归并适配**：早期 Hub 数据集缓存文件为 `0444` 只读权限且缺少 `meta/episodes/{chunk_index,file_index}` 与 `tasks` 列。`scripts/merge_libero_3d_dataset.py` 通过零拷贝符号链接 Staging 目录与可写复制包装器，在不改动上游 `lerobot` 与 HF 缓存的前提下完成无损归并。
4. **真机部署建议**：在真机机械臂上，结合本项目的 `32.7 ms` 单步推理 + `async_skip` / `async_ensemble` 抗延迟平滑，并以“50–100 条常规遥操演示 + 20–30 条偏置/近失败态 DAgger 恢复轨迹”替代仿真特权教师，即可低成本复现上述鲁棒性收益。

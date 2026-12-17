# SmolVLA Robust-V2-Data (n=10) on LIBERO-plus 7-Axis Stratified OOD (420 Variants)

## 1. 7-Axis Perturbation Robustness Summary

| Perturbation Axis | Success / Total | Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| **Objects Layout** | 36 / 60 | **60.0%** | [47.4%, 71.4%] |
| **Camera Viewpoints** | 47 / 60 | **78.3%** | [66.4%, 86.9%] |
| **Robot Initial States** | 19 / 60 | **31.7%** | [21.3%, 44.2%] |
| **Language Instructions** | 31 / 60 | **51.7%** | [39.3%, 63.8%] |
| **Light Conditions** | 49 / 60 | **81.7%** | [70.1%, 89.4%] |
| **Background Textures** | 42 / 60 | **70.0%** | [57.5%, 80.1%] |
| **Sensor Noise** | 42 / 60 | **70.0%** | [57.5%, 80.1%] |
| **Overall (All 7 Axes)** | **266 / 420** | **63.3%** | **[58.6%, 67.8%]** |

## 2. Suite-Level OOD Summary

| Suite | Success / Total | OOD Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| `libero_spatial` | 67 / 105 | **63.8%** | [54.3%, 72.4%] |
| `libero_object` | 71 / 105 | **67.6%** | [58.2%, 75.8%] |
| `libero_goal` | 57 / 105 | **54.3%** | [44.8%, 63.5%] |
| `libero_10` | 71 / 105 | **67.6%** | [58.2%, 75.8%] |

## 3. Difficulty-Level Breakdown

| Difficulty Level | Success / Total | Success Rate |
|---:|---:|---:|
| Level 0 | 3 / 3 | 100.0% |
| Level 1 | 53 / 84 | 63.1% |
| Level 2 | 63 / 86 | 73.3% |
| Level 3 | 50 / 83 | 60.2% |
| Level 4 | 53 / 83 | 63.9% |
| Level 5 | 44 / 81 | 54.3% |

- Cumulative GPU eval time: `9964.2s` (23.72s / episode)

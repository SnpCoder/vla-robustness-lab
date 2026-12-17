# Pi0.5 (lerobot/pi05_libero_finetuned, n=10) — LIBERO-plus 7-Axis OOD Report

## 1. 7-Axis Perturbation Robustness Summary

| Perturbation Axis | Success / Total | Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| **Objects Layout** | 54 / 60 | **90.0%** | [79.9%, 95.3%] |
| **Camera Viewpoints** | 45 / 60 | **75.0%** | [62.8%, 84.2%] |
| **Robot Initial States** | 51 / 60 | **85.0%** | [73.9%, 91.9%] |
| **Language Instructions** | 52 / 60 | **86.7%** | [75.8%, 93.1%] |
| **Light Conditions** | 60 / 60 | **100.0%** | [94.0%, 100.0%] |
| **Background Textures** | 58 / 60 | **96.7%** | [88.6%, 99.1%] |
| **Sensor Noise** | 58 / 60 | **96.7%** | [88.6%, 99.1%] |
| **Overall (All 7 Axes)** | **378 / 420** | **90.0%** | **[86.8%, 92.5%]** |

## 2. Suite-Level OOD Summary

| Suite | Success / Total | OOD Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| `libero_spatial` | 99 / 105 | **94.3%** | [88.1%, 97.4%] |
| `libero_object` | 94 / 105 | **89.5%** | [82.2%, 94.0%] |
| `libero_goal` | 88 / 105 | **83.8%** | [75.6%, 89.6%] |
| `libero_10` | 97 / 105 | **92.4%** | [85.7%, 96.1%] |

## 3. Difficulty-Level Breakdown

| Difficulty Level | Success / Total | Success Rate |
|---:|---:|---:|
| Level 0 | 3 / 3 | 100.0% |
| Level 1 | 81 / 84 | 96.4% |
| Level 2 | 84 / 86 | 97.7% |
| Level 3 | 74 / 83 | 89.2% |
| Level 4 | 75 / 83 | 90.4% |
| Level 5 | 61 / 81 | 75.3% |

- Cumulative GPU eval time: `6124.1s` (14.58s / episode)

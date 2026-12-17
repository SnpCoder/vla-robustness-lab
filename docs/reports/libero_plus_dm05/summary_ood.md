# DM0.5 SOTA Reference on LIBERO-plus 7-Axis Stratified OOD (420 Variants)

## 1. 7-Axis Perturbation Robustness Summary

| Perturbation Axis | Success / Total | Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| **Objects Layout** | 51 / 60 | **85.0%** | [73.9%, 91.9%] |
| **Camera Viewpoints** | 39 / 60 | **65.0%** | [52.4%, 75.8%] |
| **Robot Initial States** | 52 / 60 | **86.7%** | [75.8%, 93.1%] |
| **Language Instructions** | 57 / 60 | **95.0%** | [86.3%, 98.3%] |
| **Light Conditions** | 58 / 60 | **96.7%** | [88.6%, 99.1%] |
| **Background Textures** | 59 / 60 | **98.3%** | [91.1%, 99.7%] |
| **Sensor Noise** | 42 / 60 | **70.0%** | [57.5%, 80.1%] |
| **Overall (All 7 Axes)** | **358 / 420** | **85.2%** | **[81.5%, 88.3%]** |

## 2. Suite-Level OOD Summary

| Suite | Success / Total | OOD Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| `libero_spatial` | 83 / 105 | **79.0%** | [70.3%, 85.7%] |
| `libero_object` | 87 / 105 | **82.9%** | [74.5%, 88.9%] |
| `libero_goal` | 91 / 105 | **86.7%** | [78.9%, 91.9%] |
| `libero_10` | 97 / 105 | **92.4%** | [85.7%, 96.1%] |

## 3. Difficulty-Level Breakdown

| Difficulty Level | Success / Total | Success Rate |
|---:|---:|---:|
| Level 0 | 3 / 3 | 100.0% |
| Level 1 | 81 / 84 | 96.4% |
| Level 2 | 82 / 86 | 95.3% |
| Level 3 | 64 / 83 | 77.1% |
| Level 4 | 67 / 83 | 80.7% |
| Level 5 | 61 / 81 | 75.3% |

- Cumulative GPU eval time: `9117.3s` (21.71s / episode)

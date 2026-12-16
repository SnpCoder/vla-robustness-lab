# SmolVLA 50k (n_action_steps=10) — LIBERO-plus 7-Axis OOD Robustness Report

## 1. 7-Axis Perturbation Robustness Summary

| Perturbation Axis | Success / Total | Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| **Objects Layout** | 22 / 60 | **36.7%** | [25.6%, 49.3%] |
| **Camera Viewpoints** | 0 / 60 | **0.0%** | [0.0%, 6.0%] |
| **Robot Initial States** | 2 / 60 | **3.3%** | [0.9%, 11.4%] |
| **Language Instructions** | 8 / 60 | **13.3%** | [6.9%, 24.2%] |
| **Light Conditions** | 32 / 60 | **53.3%** | [40.9%, 65.4%] |
| **Background Textures** | 32 / 60 | **53.3%** | [40.9%, 65.4%] |
| **Sensor Noise** | 0 / 60 | **0.0%** | [0.0%, 6.0%] |
| **Overall (All 7 Axes)** | **96 / 420** | **22.9%** | **[19.1%, 27.1%]** |

## 2. Suite-Level OOD Summary

| Suite | Success / Total | OOD Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| `libero_spatial` | 27 / 105 | **25.7%** | [18.3%, 34.8%] |
| `libero_object` | 32 / 105 | **30.5%** | [22.5%, 39.8%] |
| `libero_goal` | 16 / 105 | **15.2%** | [9.6%, 23.3%] |
| `libero_10` | 21 / 105 | **20.0%** | [13.5%, 28.6%] |

## 3. Difficulty-Level Breakdown

| Difficulty Level | Success / Total | Success Rate |
|---:|---:|---:|
| Level 0 | 2 / 3 | 66.7% |
| Level 1 | 27 / 84 | 32.1% |
| Level 2 | 27 / 86 | 31.4% |
| Level 3 | 16 / 83 | 19.3% |
| Level 4 | 15 / 83 | 18.1% |
| Level 5 | 9 / 81 | 11.1% |

- Cumulative GPU eval time: `11413.3s` (27.17s / episode)

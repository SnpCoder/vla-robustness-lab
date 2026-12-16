# SmolVLA Robust-V1 (Ours, n=10) — LIBERO-plus 7-Axis OOD Robustness Report

## 1. 7-Axis Perturbation Robustness Summary

| Perturbation Axis | Success / Total | Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| **Objects Layout** | 31 / 60 | **51.7%** | [39.3%, 63.8%] |
| **Camera Viewpoints** | 18 / 60 | **30.0%** | [19.9%, 42.5%] |
| **Robot Initial States** | 4 / 60 | **6.7%** | [2.6%, 15.9%] |
| **Language Instructions** | 21 / 60 | **35.0%** | [24.2%, 47.6%] |
| **Light Conditions** | 44 / 60 | **73.3%** | [61.0%, 82.9%] |
| **Background Textures** | 48 / 60 | **80.0%** | [68.2%, 88.2%] |
| **Sensor Noise** | 19 / 60 | **31.7%** | [21.3%, 44.2%] |
| **Overall (All 7 Axes)** | **185 / 420** | **44.0%** | **[39.4%, 48.8%]** |

## 2. Suite-Level OOD Summary

| Suite | Success / Total | OOD Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| `libero_spatial` | 50 / 105 | **47.6%** | [38.3%, 57.1%] |
| `libero_object` | 52 / 105 | **49.5%** | [40.1%, 58.9%] |
| `libero_goal` | 39 / 105 | **37.1%** | [28.5%, 46.7%] |
| `libero_10` | 44 / 105 | **41.9%** | [32.9%, 51.5%] |

## 3. Difficulty-Level Breakdown

| Difficulty Level | Success / Total | Success Rate |
|---:|---:|---:|
| Level 0 | 3 / 3 | 100.0% |
| Level 1 | 43 / 84 | 51.2% |
| Level 2 | 43 / 86 | 50.0% |
| Level 3 | 37 / 83 | 44.6% |
| Level 4 | 32 / 83 | 38.6% |
| Level 5 | 27 / 81 | 33.3% |

- Cumulative GPU eval time: `9356.9s` (22.28s / episode)

# SmolVLA Robust-V2-Fast (n=10) on LIBERO-plus 7-Axis Stratified OOD (420 Variants)

## 1. 7-Axis Perturbation Robustness Summary

| Perturbation Axis | Success / Total | Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| **Objects Layout** | 35 / 60 | **58.3%** | [45.7%, 69.9%] |
| **Camera Viewpoints** | 25 / 60 | **41.7%** | [30.1%, 54.3%] |
| **Robot Initial States** | 11 / 60 | **18.3%** | [10.6%, 29.9%] |
| **Language Instructions** | 31 / 60 | **51.7%** | [39.3%, 63.8%] |
| **Light Conditions** | 53 / 60 | **88.3%** | [77.8%, 94.2%] |
| **Background Textures** | 30 / 60 | **50.0%** | [37.7%, 62.3%] |
| **Sensor Noise** | 46 / 60 | **76.7%** | [64.6%, 85.6%] |
| **Overall (All 7 Axes)** | **231 / 420** | **55.0%** | **[50.2%, 59.7%]** |

## 2. Suite-Level OOD Summary

| Suite | Success / Total | OOD Success Rate | 95% Wilson CI |
|---|---:|---:|---:|
| `libero_spatial` | 59 / 105 | **56.2%** | [46.6%, 65.3%] |
| `libero_object` | 57 / 105 | **54.3%** | [44.8%, 63.5%] |
| `libero_goal` | 57 / 105 | **54.3%** | [44.8%, 63.5%] |
| `libero_10` | 58 / 105 | **55.2%** | [45.7%, 64.4%] |

## 3. Difficulty-Level Breakdown

| Difficulty Level | Success / Total | Success Rate |
|---:|---:|---:|
| Level 0 | 3 / 3 | 100.0% |
| Level 1 | 48 / 84 | 57.1% |
| Level 2 | 55 / 86 | 64.0% |
| Level 3 | 46 / 83 | 55.4% |
| Level 4 | 43 / 83 | 51.8% |
| Level 5 | 36 / 81 | 44.4% |

- Cumulative GPU eval time: `10223.1s` (24.34s / episode)

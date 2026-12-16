# SmolVLA Robust-V1 (Ours, 4-Axis Post-Trained, n=10) — LIBERO 4-Suite Evaluation

## 1. Suite-Level Summary

| Suite | Tasks | Success / Total | Success Rate | 95% Wilson CI |
|---|---:|---:|---:|---:|
| `libero_spatial` | 10 | 92 / 100 | **92.0%** | [85.0%, 95.9%] |
| `libero_object` | 10 | 97 / 100 | **97.0%** | [91.5%, 99.0%] |
| `libero_goal` | 10 | 90 / 100 | **90.0%** | [82.6%, 94.5%] |
| `libero_10` | 10 | 73 / 100 | **73.0%** | [63.6%, 80.7%] |
| **Overall** | **40** | **352 / 400** | **88.0%** | **[84.4%, 90.8%]** |

- Cumulative GPU eval time (sum across workers): `2913.7s` (7.28s / episode)

## 2. Hardest Tasks (Lowest Success Rate)

| Suite | Task ID | Success | Rate | Task Description |
|---|---:|---:|---:|---|
| `libero_10` | 6 | 4/10 | 40.0% | put the white mug on the plate and put the chocolate pudding to the right of the plate |
| `libero_10` | 4 | 5/10 | 50.0% | put the white mug on the left plate and put the yellow and white mug on the right plate |
| `libero_10` | 8 | 5/10 | 50.0% | put both moka pots on the stove |
| `libero_10` | 0 | 7/10 | 70.0% | put both the alphabet soup and the tomato sauce in the basket |
| `libero_10` | 7 | 7/10 | 70.0% | put both the alphabet soup and the cream cheese box in the basket |
| `libero_goal` | 9 | 7/10 | 70.0% | put the wine bottle on the rack |
| `libero_10` | 2 | 8/10 | 80.0% | turn on the stove and put the moka pot on it |
| `libero_goal` | 3 | 8/10 | 80.0% | open the top drawer and put the bowl inside |
| `libero_goal` | 6 | 8/10 | 80.0% | put the cream cheese in the bowl |
| `libero_spatial` | 4 | 8/10 | 80.0% | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| `libero_spatial` | 8 | 8/10 | 80.0% | pick up the black bowl next to the plate and place it on the plate |
| `libero_spatial` | 9 | 8/10 | 80.0% | pick up the black bowl on the wooden cabinet and place it on the plate |
| `libero_10` | 1 | 9/10 | 90.0% | put both the cream cheese box and the butter in the basket |
| `libero_10` | 3 | 9/10 | 90.0% | put the black bowl in the bottom drawer of the cabinet and close it |
| `libero_10` | 9 | 9/10 | 90.0% | put the yellow and white mug in the microwave and close it |

## 3. Per-Task Breakdown

| Suite | Task ID | Success | Rate | Task Description |
|---|---:|---:|---:|---|
| `libero_spatial` | 0 | 10/10 | 100.0% | pick up the black bowl between the plate and the ramekin and place it on the plate |
| `libero_spatial` | 1 | 10/10 | 100.0% | pick up the black bowl next to the ramekin and place it on the plate |
| `libero_spatial` | 2 | 9/10 | 90.0% | pick up the black bowl from table center and place it on the plate |
| `libero_spatial` | 3 | 10/10 | 100.0% | pick up the black bowl on the cookie box and place it on the plate |
| `libero_spatial` | 4 | 8/10 | 80.0% | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| `libero_spatial` | 5 | 9/10 | 90.0% | pick up the black bowl on the ramekin and place it on the plate |
| `libero_spatial` | 6 | 10/10 | 100.0% | pick up the black bowl next to the cookie box and place it on the plate |
| `libero_spatial` | 7 | 10/10 | 100.0% | pick up the black bowl on the stove and place it on the plate |
| `libero_spatial` | 8 | 8/10 | 80.0% | pick up the black bowl next to the plate and place it on the plate |
| `libero_spatial` | 9 | 8/10 | 80.0% | pick up the black bowl on the wooden cabinet and place it on the plate |
| `libero_object` | 0 | 10/10 | 100.0% | pick up the alphabet soup and place it in the basket |
| `libero_object` | 1 | 10/10 | 100.0% | pick up the cream cheese and place it in the basket |
| `libero_object` | 2 | 10/10 | 100.0% | pick up the salad dressing and place it in the basket |
| `libero_object` | 3 | 9/10 | 90.0% | pick up the bbq sauce and place it in the basket |
| `libero_object` | 4 | 10/10 | 100.0% | pick up the ketchup and place it in the basket |
| `libero_object` | 5 | 9/10 | 90.0% | pick up the tomato sauce and place it in the basket |
| `libero_object` | 6 | 10/10 | 100.0% | pick up the butter and place it in the basket |
| `libero_object` | 7 | 10/10 | 100.0% | pick up the milk and place it in the basket |
| `libero_object` | 8 | 10/10 | 100.0% | pick up the chocolate pudding and place it in the basket |
| `libero_object` | 9 | 9/10 | 90.0% | pick up the orange juice and place it in the basket |
| `libero_goal` | 0 | 10/10 | 100.0% | open the middle drawer of the cabinet |
| `libero_goal` | 1 | 9/10 | 90.0% | put the bowl on the stove |
| `libero_goal` | 2 | 9/10 | 90.0% | put the wine bottle on top of the cabinet |
| `libero_goal` | 3 | 8/10 | 80.0% | open the top drawer and put the bowl inside |
| `libero_goal` | 4 | 10/10 | 100.0% | put the bowl on top of the cabinet |
| `libero_goal` | 5 | 10/10 | 100.0% | push the plate to the front of the stove |
| `libero_goal` | 6 | 8/10 | 80.0% | put the cream cheese in the bowl |
| `libero_goal` | 7 | 10/10 | 100.0% | turn on the stove |
| `libero_goal` | 8 | 9/10 | 90.0% | put the bowl on the plate |
| `libero_goal` | 9 | 7/10 | 70.0% | put the wine bottle on the rack |
| `libero_10` | 0 | 7/10 | 70.0% | put both the alphabet soup and the tomato sauce in the basket |
| `libero_10` | 1 | 9/10 | 90.0% | put both the cream cheese box and the butter in the basket |
| `libero_10` | 2 | 8/10 | 80.0% | turn on the stove and put the moka pot on it |
| `libero_10` | 3 | 9/10 | 90.0% | put the black bowl in the bottom drawer of the cabinet and close it |
| `libero_10` | 4 | 5/10 | 50.0% | put the white mug on the left plate and put the yellow and white mug on the right plate |
| `libero_10` | 5 | 10/10 | 100.0% | pick up the book and place it in the back compartment of the caddy |
| `libero_10` | 6 | 4/10 | 40.0% | put the white mug on the plate and put the chocolate pudding to the right of the plate |
| `libero_10` | 7 | 7/10 | 70.0% | put both the alphabet soup and the cream cheese box in the basket |
| `libero_10` | 8 | 5/10 | 50.0% | put both moka pots on the stove |
| `libero_10` | 9 | 9/10 | 90.0% | put the yellow and white mug in the microwave and close it |

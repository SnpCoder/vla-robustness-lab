# SmolVLA 50k Baseline (DDP BF16) — LIBERO 4-Suite Formal Evaluation

## 1. Suite-Level Summary

| Suite | Tasks | Success / Total | Success Rate | 95% Wilson CI |
|---|---:|---:|---:|---:|
| `libero_spatial` | 10 | 85 / 100 | **85.0%** | [76.7%, 90.7%] |
| `libero_object` | 10 | 72 / 100 | **72.0%** | [62.5%, 79.9%] |
| `libero_goal` | 10 | 82 / 100 | **82.0%** | [73.3%, 88.3%] |
| `libero_10` | 10 | 59 / 100 | **59.0%** | [49.2%, 68.1%] |
| **Overall** | **40** | **298 / 400** | **74.5%** | **[70.0%, 78.5%]** |

- Cumulative GPU eval time (sum across workers): `2441.6s` (6.10s / episode)

## 2. Hardest Tasks (Lowest Success Rate)

| Suite | Task ID | Success | Rate | Task Description |
|---|---:|---:|---:|---|
| `libero_object` | 7 | 1/10 | 10.0% | pick up the milk and place it in the basket |
| `libero_10` | 0 | 2/10 | 20.0% | put both the alphabet soup and the tomato sauce in the basket |
| `libero_10` | 7 | 4/10 | 40.0% | put both the alphabet soup and the cream cheese box in the basket |
| `libero_10` | 8 | 4/10 | 40.0% | put both moka pots on the stove |
| `libero_10` | 4 | 5/10 | 50.0% | put the white mug on the left plate and put the yellow and white mug on the right plate |
| `libero_10` | 9 | 5/10 | 50.0% | put the yellow and white mug in the microwave and close it |
| `libero_object` | 0 | 5/10 | 50.0% | pick up the alphabet soup and place it in the basket |
| `libero_10` | 1 | 6/10 | 60.0% | put both the cream cheese box and the butter in the basket |
| `libero_goal` | 6 | 6/10 | 60.0% | put the cream cheese in the bowl |
| `libero_goal` | 9 | 6/10 | 60.0% | put the wine bottle on the rack |
| `libero_object` | 1 | 6/10 | 60.0% | pick up the cream cheese and place it in the basket |
| `libero_spatial` | 8 | 6/10 | 60.0% | pick up the black bowl next to the plate and place it on the plate |
| `libero_10` | 3 | 7/10 | 70.0% | put the black bowl in the bottom drawer of the cabinet and close it |
| `libero_10` | 6 | 7/10 | 70.0% | put the white mug on the plate and put the chocolate pudding to the right of the plate |
| `libero_goal` | 3 | 7/10 | 70.0% | open the top drawer and put the bowl inside |

## 3. Per-Task Breakdown

| Suite | Task ID | Success | Rate | Task Description |
|---|---:|---:|---:|---|
| `libero_spatial` | 0 | 8/10 | 80.0% | pick up the black bowl between the plate and the ramekin and place it on the plate |
| `libero_spatial` | 1 | 8/10 | 80.0% | pick up the black bowl next to the ramekin and place it on the plate |
| `libero_spatial` | 2 | 10/10 | 100.0% | pick up the black bowl from table center and place it on the plate |
| `libero_spatial` | 3 | 9/10 | 90.0% | pick up the black bowl on the cookie box and place it on the plate |
| `libero_spatial` | 4 | 8/10 | 80.0% | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| `libero_spatial` | 5 | 9/10 | 90.0% | pick up the black bowl on the ramekin and place it on the plate |
| `libero_spatial` | 6 | 8/10 | 80.0% | pick up the black bowl next to the cookie box and place it on the plate |
| `libero_spatial` | 7 | 10/10 | 100.0% | pick up the black bowl on the stove and place it on the plate |
| `libero_spatial` | 8 | 6/10 | 60.0% | pick up the black bowl next to the plate and place it on the plate |
| `libero_spatial` | 9 | 9/10 | 90.0% | pick up the black bowl on the wooden cabinet and place it on the plate |
| `libero_object` | 0 | 5/10 | 50.0% | pick up the alphabet soup and place it in the basket |
| `libero_object` | 1 | 6/10 | 60.0% | pick up the cream cheese and place it in the basket |
| `libero_object` | 2 | 7/10 | 70.0% | pick up the salad dressing and place it in the basket |
| `libero_object` | 3 | 7/10 | 70.0% | pick up the bbq sauce and place it in the basket |
| `libero_object` | 4 | 9/10 | 90.0% | pick up the ketchup and place it in the basket |
| `libero_object` | 5 | 7/10 | 70.0% | pick up the tomato sauce and place it in the basket |
| `libero_object` | 6 | 10/10 | 100.0% | pick up the butter and place it in the basket |
| `libero_object` | 7 | 1/10 | 10.0% | pick up the milk and place it in the basket |
| `libero_object` | 8 | 10/10 | 100.0% | pick up the chocolate pudding and place it in the basket |
| `libero_object` | 9 | 10/10 | 100.0% | pick up the orange juice and place it in the basket |
| `libero_goal` | 0 | 9/10 | 90.0% | open the middle drawer of the cabinet |
| `libero_goal` | 1 | 8/10 | 80.0% | put the bowl on the stove |
| `libero_goal` | 2 | 8/10 | 80.0% | put the wine bottle on top of the cabinet |
| `libero_goal` | 3 | 7/10 | 70.0% | open the top drawer and put the bowl inside |
| `libero_goal` | 4 | 9/10 | 90.0% | put the bowl on top of the cabinet |
| `libero_goal` | 5 | 10/10 | 100.0% | push the plate to the front of the stove |
| `libero_goal` | 6 | 6/10 | 60.0% | put the cream cheese in the bowl |
| `libero_goal` | 7 | 10/10 | 100.0% | turn on the stove |
| `libero_goal` | 8 | 9/10 | 90.0% | put the bowl on the plate |
| `libero_goal` | 9 | 6/10 | 60.0% | put the wine bottle on the rack |
| `libero_10` | 0 | 2/10 | 20.0% | put both the alphabet soup and the tomato sauce in the basket |
| `libero_10` | 1 | 6/10 | 60.0% | put both the cream cheese box and the butter in the basket |
| `libero_10` | 2 | 9/10 | 90.0% | turn on the stove and put the moka pot on it |
| `libero_10` | 3 | 7/10 | 70.0% | put the black bowl in the bottom drawer of the cabinet and close it |
| `libero_10` | 4 | 5/10 | 50.0% | put the white mug on the left plate and put the yellow and white mug on the right plate |
| `libero_10` | 5 | 10/10 | 100.0% | pick up the book and place it in the back compartment of the caddy |
| `libero_10` | 6 | 7/10 | 70.0% | put the white mug on the plate and put the chocolate pudding to the right of the plate |
| `libero_10` | 7 | 4/10 | 40.0% | put both the alphabet soup and the cream cheese box in the basket |
| `libero_10` | 8 | 4/10 | 40.0% | put both moka pots on the stove |
| `libero_10` | 9 | 5/10 | 50.0% | put the yellow and white mug in the microwave and close it |

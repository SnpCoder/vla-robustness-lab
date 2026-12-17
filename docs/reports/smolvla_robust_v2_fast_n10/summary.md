# SmolVLA Robust-V2-Fast (n=10) Standard LIBERO 4-Suite

## 1. Suite-Level Summary

| Suite | Tasks | Success / Total | Success Rate | 95% Wilson CI |
|---|---:|---:|---:|---:|
| `libero_spatial` | 10 | 86 / 100 | **86.0%** | [77.9%, 91.5%] |
| `libero_object` | 10 | 85 / 100 | **85.0%** | [76.7%, 90.7%] |
| `libero_goal` | 10 | 87 / 100 | **87.0%** | [79.0%, 92.2%] |
| `libero_10` | 10 | 80 / 100 | **80.0%** | [71.1%, 86.7%] |
| **Overall** | **40** | **338 / 400** | **84.5%** | **[80.6%, 87.7%]** |

- Cumulative GPU eval time (sum across workers): `4582.1s` (11.46s / episode)

## 2. Hardest Tasks (Lowest Success Rate)

| Suite | Task ID | Success | Rate | Task Description |
|---|---:|---:|---:|---|
| `libero_10` | 8 | 5/10 | 50.0% | put both moka pots on the stove |
| `libero_10` | 9 | 5/10 | 50.0% | put the yellow and white mug in the microwave and close it |
| `libero_goal` | 3 | 6/10 | 60.0% | open the top drawer and put the bowl inside |
| `libero_goal` | 9 | 6/10 | 60.0% | put the wine bottle on the rack |
| `libero_10` | 0 | 7/10 | 70.0% | put both the alphabet soup and the tomato sauce in the basket |
| `libero_10` | 4 | 7/10 | 70.0% | put the white mug on the left plate and put the yellow and white mug on the right plate |
| `libero_10` | 6 | 7/10 | 70.0% | put the white mug on the plate and put the chocolate pudding to the right of the plate |
| `libero_object` | 3 | 7/10 | 70.0% | pick up the bbq sauce and place it in the basket |
| `libero_object` | 4 | 7/10 | 70.0% | pick up the ketchup and place it in the basket |
| `libero_object` | 7 | 7/10 | 70.0% | pick up the milk and place it in the basket |
| `libero_spatial` | 3 | 7/10 | 70.0% | pick up the black bowl on the cookie box and place it on the plate |
| `libero_spatial` | 4 | 7/10 | 70.0% | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| `libero_goal` | 5 | 8/10 | 80.0% | push the plate to the front of the stove |
| `libero_object` | 5 | 8/10 | 80.0% | pick up the tomato sauce and place it in the basket |
| `libero_spatial` | 1 | 8/10 | 80.0% | pick up the black bowl next to the ramekin and place it on the plate |

## 3. Per-Task Breakdown

| Suite | Task ID | Success | Rate | Task Description |
|---|---:|---:|---:|---|
| `libero_spatial` | 0 | 10/10 | 100.0% | pick up the black bowl between the plate and the ramekin and place it on the plate |
| `libero_spatial` | 1 | 8/10 | 80.0% | pick up the black bowl next to the ramekin and place it on the plate |
| `libero_spatial` | 2 | 10/10 | 100.0% | pick up the black bowl from table center and place it on the plate |
| `libero_spatial` | 3 | 7/10 | 70.0% | pick up the black bowl on the cookie box and place it on the plate |
| `libero_spatial` | 4 | 7/10 | 70.0% | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate |
| `libero_spatial` | 5 | 8/10 | 80.0% | pick up the black bowl on the ramekin and place it on the plate |
| `libero_spatial` | 6 | 9/10 | 90.0% | pick up the black bowl next to the cookie box and place it on the plate |
| `libero_spatial` | 7 | 9/10 | 90.0% | pick up the black bowl on the stove and place it on the plate |
| `libero_spatial` | 8 | 9/10 | 90.0% | pick up the black bowl next to the plate and place it on the plate |
| `libero_spatial` | 9 | 9/10 | 90.0% | pick up the black bowl on the wooden cabinet and place it on the plate |
| `libero_object` | 0 | 10/10 | 100.0% | pick up the alphabet soup and place it in the basket |
| `libero_object` | 1 | 10/10 | 100.0% | pick up the cream cheese and place it in the basket |
| `libero_object` | 2 | 9/10 | 90.0% | pick up the salad dressing and place it in the basket |
| `libero_object` | 3 | 7/10 | 70.0% | pick up the bbq sauce and place it in the basket |
| `libero_object` | 4 | 7/10 | 70.0% | pick up the ketchup and place it in the basket |
| `libero_object` | 5 | 8/10 | 80.0% | pick up the tomato sauce and place it in the basket |
| `libero_object` | 6 | 9/10 | 90.0% | pick up the butter and place it in the basket |
| `libero_object` | 7 | 7/10 | 70.0% | pick up the milk and place it in the basket |
| `libero_object` | 8 | 9/10 | 90.0% | pick up the chocolate pudding and place it in the basket |
| `libero_object` | 9 | 9/10 | 90.0% | pick up the orange juice and place it in the basket |
| `libero_goal` | 0 | 10/10 | 100.0% | open the middle drawer of the cabinet |
| `libero_goal` | 1 | 10/10 | 100.0% | put the bowl on the stove |
| `libero_goal` | 2 | 9/10 | 90.0% | put the wine bottle on top of the cabinet |
| `libero_goal` | 3 | 6/10 | 60.0% | open the top drawer and put the bowl inside |
| `libero_goal` | 4 | 10/10 | 100.0% | put the bowl on top of the cabinet |
| `libero_goal` | 5 | 8/10 | 80.0% | push the plate to the front of the stove |
| `libero_goal` | 6 | 9/10 | 90.0% | put the cream cheese in the bowl |
| `libero_goal` | 7 | 10/10 | 100.0% | turn on the stove |
| `libero_goal` | 8 | 9/10 | 90.0% | put the bowl on the plate |
| `libero_goal` | 9 | 6/10 | 60.0% | put the wine bottle on the rack |
| `libero_10` | 0 | 7/10 | 70.0% | put both the alphabet soup and the tomato sauce in the basket |
| `libero_10` | 1 | 10/10 | 100.0% | put both the cream cheese box and the butter in the basket |
| `libero_10` | 2 | 9/10 | 90.0% | turn on the stove and put the moka pot on it |
| `libero_10` | 3 | 10/10 | 100.0% | put the black bowl in the bottom drawer of the cabinet and close it |
| `libero_10` | 4 | 7/10 | 70.0% | put the white mug on the left plate and put the yellow and white mug on the right plate |
| `libero_10` | 5 | 10/10 | 100.0% | pick up the book and place it in the back compartment of the caddy |
| `libero_10` | 6 | 7/10 | 70.0% | put the white mug on the plate and put the chocolate pudding to the right of the plate |
| `libero_10` | 7 | 10/10 | 100.0% | put both the alphabet soup and the cream cheese box in the basket |
| `libero_10` | 8 | 5/10 | 50.0% | put both moka pots on the stove |
| `libero_10` | 9 | 5/10 | 50.0% | put the yellow and white mug in the microwave and close it |

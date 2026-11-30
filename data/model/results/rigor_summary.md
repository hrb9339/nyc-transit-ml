# How unlike the training stations are the candidate sites? (2026-11-30)

Scoring model: **avg_access_exact** (144 features).

A classifier separates stations from candidate hexagons with **AUC 0.968** (all candidates) and **0.948** (eligible candidates only); 0.5 would mean indistinguishable. Most telling features (impurity importance):

|                         |   importance |
|:------------------------|-------------:|
| nearest_other_station_m |        0.081 |
| other_stations_1km      |        0.064 |
| ex_population           |        0.06  |
| ex_retail_floor_m2      |        0.056 |
| ex_res_units            |        0.052 |
| ex_floor_area_m2        |        0.051 |
| ex_res_floor_m2         |        0.037 |
| ex_pop_density          |        0.027 |

Novelty = mean distance to the 10 most similar training stations from other neighborhoods (log-standardized features). Held-out error grows with novelty (Spearman 0.26):

| quintile   |   stations |   novelty_mean |   mean_abs_error_log |
|:-----------|-----------:|---------------:|---------------------:|
| Q1         |         85 |          6.293 |                0.312 |
| Q2         |         85 |          7.419 |                0.367 |
| Q3         |         84 |          8.656 |                0.414 |
| Q4         |         85 |         10.024 |                0.47  |
| Q5         |         85 |         13.849 |                0.613 |

Candidates beyond the 95th percentile of station novelty (13.91) are flagged **out of range**: 674 of 1080 (178 of 545 eligible). Their novelty, the flag and novelty-scaled 90% ranges are added to candidate_predictions.csv.

# How unlike the training stations are the candidate sites? (2026-12-01)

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

## Do held-out errors cluster in space? (Moran's I, 8 nearest stations)

| model            |   morans_I |   p_value |
|:-----------------|-----------:|----------:|
| avg_access_exact |      0.082 |     0.002 |
| drm              |      0.14  |     0.001 |
| rf               |      0.129 |     0.001 |
| mean             |      0.592 |     0.001 |

I near 0 = errors are spatially random; positive and significant = neighbouring stations are mis-predicted together, i.e. something spatial is missing from the features.

## Would more stations help? (held-out R² vs training size, whole neighborhoods subsampled)

|   train_fraction |   train_stations |   mean |   std |
|-----------------:|-----------------:|-------:|------:|
|             0.25 |               85 |  0.532 | 0.018 |
|             0.5  |              170 |  0.575 | 0.031 |
|             0.75 |              254 |  0.619 | 0.003 |
|             1    |              339 |  0.661 | 0     |

## Who lives where the model points? (population-weighted, ACS)

| group                         |   median_hh_income |   share_no_vehicle |   share_below_poverty |
|:------------------------------|-------------------:|-------------------:|----------------------:|
| top 20 by new riders          |            72047.7 |              0.565 |                 0.21  |
| stations picked one at a time |            83648.9 |              0.613 |                 0.164 |
| top 20 by night need          |            66414.6 |              0.641 |                 0.249 |
| all eligible candidates       |            85543   |              0.449 |                 0.171 |

Ridership-maximizing sites and high-need sites need not be the same places; comparing the rows shows whether optimizing riders favours better-off or car-free neighbourhoods. (Median over station hexagons: income 80,850, no-vehicle share 0.67.)

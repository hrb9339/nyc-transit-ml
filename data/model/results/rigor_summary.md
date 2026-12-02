# How far can the scoring model be trusted? (2026-12-01)

Scoring model: **avg_access_exact** (144 features). Held-out = whole neighborhoods (5 folds by NTA). Each section answers one question.

## 1. Distribution shift: are candidate sites like the stations the model learned from?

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

Candidates beyond the 95th percentile of station novelty (13.91) are flagged **out of range**: 674 of 1080 (178 of 545 eligible).

## 2. Are the prediction intervals honest? (split-conformal, 90%)

Calibrated on held-out residuals of the training neighborhoods only, then checked on the held-out neighborhood (nested), so coverage is measured on stations the calibration never saw.

| interval       |   target_coverage |   coverage |   coverage_most_novel_20pct |   median_width_log |   median_ratio_hi_lo |
|:---------------|------------------:|-----------:|----------------------------:|-------------------:|---------------------:|
| plain          |               0.9 |      0.901 |                       0.788 |              1.972 |                7.184 |
| novelty-scaled |               0.9 |      0.901 |                       0.918 |              1.826 |                6.208 |

Novelty-scaled intervals are wider where the model is extrapolating; candidate intervals (`riders_lo90`, `riders_hi90` in candidate_predictions.csv) use them.

## 3. Do held-out errors cluster in space? (Moran's I, 8 nearest stations)

| model            |   morans_I |   p_value |
|:-----------------|-----------:|----------:|
| avg_access_exact |      0.082 |     0.003 |
| drm              |      0.14  |     0.001 |
| rf               |      0.129 |     0.001 |
| mean             |      0.592 |     0.001 |

I near 0 = errors are spatially random; positive and significant = neighbouring stations are mis-predicted together, i.e. something spatial is missing from the features.

## 4. Would more stations help? (held-out R² vs training size, whole neighborhoods subsampled)

|   train_fraction |   train_stations |   mean |   std |
|-----------------:|-----------------:|-------:|------:|
|             0.25 |               85 |  0.532 | 0.018 |
|             0.5  |              170 |  0.575 | 0.031 |
|             0.75 |              254 |  0.619 | 0.003 |
|             1    |              339 |  0.661 | 0     |

## 5. Partial dependence: rigor_partial_dependence.csv (nearest_other_station_m, ex_retail_floor_m2, net_jobs_30min, net_reach_30min, other_stations_1km, share_commute_drive_alone)

## 6. How stable are the top 20 sites? (shared with the scoring model's top 20)

| variant                                                |   top20_shared |   spearman_all_eligible |
|:-------------------------------------------------------|---------------:|------------------------:|
| model: rf_access                                       |             11 |                   0.922 |
| model: linear_access                                   |             16 |                   0.955 |
| model: drm_access                                      |              8 |                   0.893 |
| model: rf                                              |             10 |                   0.91  |
| model: linear_walk                                     |             11 |                   0.905 |
| model: drm                                             |              7 |                   0.86  |
| target: 2019 ridership (pre-COVID)                     |             17 |                   0.99  |
| new riders = predicted only (ignore existing coverage) |              5 |                   0.502 |
| coverage: subway only (ignore LIRR/MNR/PATH)           |             15 |                   0.911 |
| cautious: 90% lower bound x coverage                   |             12 |                   0.91  |

## 7. How stable is the need map? (top 20 hexagons shared with the default: walk, 400-1,200 m, a = 0.5)

|                                      |   top20_shared |   spearman |
|:-------------------------------------|---------------:|-----------:|
| ('night', 'walk 800 m cutoff (0/1)') |             14 |      0.786 |
| ('night', 'walk 400-800 m')          |             12 |      0.982 |
| ('night', 'walk 800-1600 m')         |             10 |      0.748 |
| ('night', 'straight-line distance')  |             14 |      0.932 |
| ('day', 'walk 800 m cutoff (0/1)')   |             14 |      0.768 |
| ('day', 'walk 400-800 m')            |             14 |      0.981 |
| ('day', 'walk 800-1600 m')           |             10 |      0.721 |
| ('day', 'straight-line distance')    |             14 |      0.927 |
| ('day', 'a = 0.25')                  |             15 |      0.993 |
| ('day', 'a = 0.75')                  |             17 |      0.997 |

## 8. Who lives where the model points? (population-weighted, ACS)

| group                         |   median_hh_income |   share_no_vehicle |   share_below_poverty |
|:------------------------------|-------------------:|-------------------:|----------------------:|
| top 20 by new riders          |            72047.7 |              0.565 |                 0.21  |
| stations picked one at a time |            83648.9 |              0.613 |                 0.164 |
| top 20 by night need          |            66414.6 |              0.641 |                 0.249 |
| all eligible candidates       |            85543   |              0.449 |                 0.171 |

Ridership-maximizing sites and high-need sites need not be the same places; comparing the rows shows whether optimizing riders favours better-off or car-free neighbourhoods. (Median over station hexagons: income 80,850, no-vehicle share 0.67.)

# Ridership model results (2026-11-29)

424 subway station complexes, target log(1 + mean weekday entries, 2025). Feature sets: `hex` (127), `hex_no_students` (120), `walk` (128), `hex+walk` (249), `hex+net` (134), `walk+net` (135), `walk_exact` (128), `hex+access+exact` (144). Scores are on stations the model did not train on. Every run is also logged in `experiments.csv`.

**Best held-out model: drm_exact** (explains existing ridership). **Scoring model for candidate sites: avg_access_exact**: it uses where a station sits in the network (what can be reached in 30 minutes) but not its service level (routes, trains/hour, transfer). Service follows demand (the MTA runs more trains where riders are) and is unknown for a new station, so models that use it explain existing stations well but under-predict new one-line stations; see the back-tests.

## Whole neighborhoods held out (5 folds by NTA, mean of 3 shuffles; r2_log_sd = spread)

| model             |   r2_log |   mae_log |   rmse_log |   mae_riders |   rmse_riders |   median_abs_pct_err |   spearman |   r2_log_sd |
|:------------------|---------:|----------:|-----------:|-------------:|--------------:|---------------------:|-----------:|------------:|
| mean              |   -0.015 |     0.767 |      0.985 |      6592.1  |      14257.2  |               58.444 |     -0.135 |       0.008 |
| people            |    0.378 |     0.6   |      0.771 |      5420.75 |      11965.1  |               47.162 |      0.606 |       0.014 |
| linear            |    0.57  |     0.487 |      0.64  |      4854.37 |      11378.8  |               37.522 |      0.759 |       0.017 |
| rf_no_stud        |    0.569 |     0.49  |      0.642 |      4882.65 |      11779.1  |               36.207 |      0.744 |       0.01  |
| rf                |    0.573 |     0.489 |      0.639 |      4856.88 |      11736.9  |               35.258 |      0.746 |       0.007 |
| people_walk       |    0.439 |     0.577 |      0.732 |      5292.39 |      11673.5  |               46.603 |      0.632 |       0.011 |
| linear_walk       |    0.595 |     0.484 |      0.621 |      4885.15 |      11550.4  |               38.281 |      0.764 |       0.012 |
| rf_walk           |    0.546 |     0.507 |      0.658 |      4980.19 |      11721.4  |               38.759 |      0.733 |       0.011 |
| rf_both           |    0.562 |     0.499 |      0.647 |      4929.58 |      11633.5  |               37.777 |      0.742 |       0.012 |
| floor_area_walk   |    0.47  |     0.56  |      0.711 |      5185.81 |      11609.7  |               45.692 |      0.651 |       0.011 |
| gbm               |    0.551 |     0.5   |      0.655 |      4977.19 |      12050.6  |               36.975 |      0.742 |       0.028 |
| gbm_walk          |    0.514 |     0.524 |      0.681 |      5095.42 |      11894.7  |               39.452 |      0.719 |       0.016 |
| linear_net        |    0.724 |     0.398 |      0.513 |      3464.26 |       6835.88 |               30.37  |      0.83  |       0.01  |
| rf_net            |    0.72  |     0.403 |      0.517 |      3660.9  |       9154.78 |               30.941 |      0.821 |       0.01  |
| linear_walk_net   |    0.678 |     0.396 |      0.551 |      9291.06 |     128388    |               30.475 |      0.829 |       0.092 |
| rf_walk_net       |    0.712 |     0.412 |      0.525 |      3698.56 |       9193.09 |               32.349 |      0.818 |       0.006 |
| drm               |    0.743 |     0.394 |      0.495 |      3154.83 |       5664.49 |               31.415 |      0.827 |       0.002 |
| rf_access         |    0.615 |     0.469 |      0.606 |      4497.76 |      10772.5  |               35.298 |      0.757 |       0.01  |
| linear_access     |    0.6   |     0.477 |      0.618 |      4732.26 |      11266.9  |               35.851 |      0.774 |       0.009 |
| drm_access        |    0.609 |     0.48  |      0.611 |      4675.65 |      10640.6  |               37.081 |      0.763 |       0.011 |
| avg_access        |    0.633 |     0.455 |      0.592 |      4474.06 |      10925.3  |               33.593 |      0.781 |       0.01  |
| people_walk_exact |    0.412 |     0.584 |      0.749 |      5319    |      11832.5  |               46.476 |      0.638 |       0.023 |
| linear_walk_exact |    0.598 |     0.481 |      0.619 |      4845.11 |      11419.6  |               37.467 |      0.767 |       0.007 |
| rf_walk_exact     |    0.551 |     0.502 |      0.654 |      4978.91 |      11756.8  |               38.684 |      0.738 |       0.009 |
| avg_access_exact  |    0.647 |     0.44  |      0.58  |      4378    |      10806.6  |               31.226 |      0.794 |       0.013 |
| drm_exact         |    0.745 |     0.389 |      0.493 |      3135.02 |       5795.11 |               30.862 |      0.836 |       0.005 |
| drm_access_exact  |    0.606 |     0.476 |      0.613 |      4643.21 |      10776.6  |               35.392 |      0.773 |       0.016 |

## Whole boroughs held out

| model             |   r2_log |   mae_log |   rmse_log |   mae_riders |   rmse_riders |   median_abs_pct_err |   spearman |
|:------------------|---------:|----------:|-----------:|-------------:|--------------:|---------------------:|-----------:|
| mean              |   -0.225 |     0.852 |      1.081 |      7047.74 |      14633.6  |               65.695 |     -0.408 |
| people            |    0.363 |     0.612 |      0.78  |      5497.65 |      12417.8  |               48.655 |      0.59  |
| linear            |    0.394 |     0.587 |      0.76  |      5531.31 |      10749.6  |               44.294 |      0.669 |
| rf_no_stud        |    0.472 |     0.533 |      0.71  |      5107.9  |      12634.3  |               37.165 |      0.714 |
| rf                |    0.469 |     0.535 |      0.712 |      5098.62 |      12574.9  |               37.787 |      0.706 |
| people_walk       |    0.434 |     0.583 |      0.735 |      5322.68 |      12003.7  |               47.937 |      0.622 |
| linear_walk       |    0.508 |     0.545 |      0.685 |      5020.48 |      11557.5  |               40.967 |      0.709 |
| rf_walk           |    0.442 |     0.556 |      0.73  |      5292.75 |      12659.9  |               39.712 |      0.683 |
| rf_both           |    0.454 |     0.548 |      0.722 |      5249.85 |      12655.5  |               38.669 |      0.696 |
| floor_area_walk   |    0.478 |     0.559 |      0.706 |      5148.8  |      11598.3  |               45.354 |      0.649 |
| gbm               |    0.448 |     0.548 |      0.726 |      5176.15 |      12722.9  |               38.74  |      0.684 |
| gbm_walk          |    0.404 |     0.568 |      0.754 |      5350.58 |      12880.1  |               39.965 |      0.666 |
| linear_net        |    0.545 |     0.505 |      0.659 |      4684.32 |       8965.87 |               38.662 |      0.763 |
| rf_net            |    0.568 |     0.496 |      0.642 |      4719.72 |      11560.3  |               37.366 |      0.779 |
| linear_walk_net   |    0.599 |     0.478 |      0.619 |      3766.82 |       6738.35 |               35.302 |      0.76  |
| rf_walk_net       |    0.569 |     0.497 |      0.641 |      4715.84 |      11560.4  |               38.419 |      0.786 |
| drm               |    0.708 |     0.427 |      0.528 |      3733.89 |       7682.01 |               34.491 |      0.813 |
| rf_access         |    0.485 |     0.527 |      0.702 |      4975.32 |      12254.7  |               35.83  |      0.716 |
| linear_access     |    0.438 |     0.568 |      0.732 |      5599.06 |      10760.7  |               44.284 |      0.699 |
| drm_access        |    0.567 |     0.509 |      0.643 |      4845.3  |      11088.1  |               40.01  |      0.742 |
| avg_access        |    0.523 |     0.52  |      0.675 |      4927.46 |      11031.5  |               39.823 |      0.725 |
| people_walk_exact |    0.387 |     0.602 |      0.765 |      5472.9  |      12510.2  |               49.005 |      0.624 |
| linear_walk_exact |    0.504 |     0.544 |      0.688 |      5008.94 |      11521.3  |               41.536 |      0.706 |
| rf_walk_exact     |    0.465 |     0.549 |      0.715 |      5254.88 |      12634.5  |               39.765 |      0.7   |
| avg_access_exact  |    0.553 |     0.503 |      0.653 |      4764.32 |      11167.1  |               39.359 |      0.747 |
| drm_exact         |    0.705 |     0.428 |      0.531 |      3854.19 |       8339.22 |               34.503 |      0.82  |
| drm_access_exact  |    0.562 |     0.509 |      0.647 |      4914.14 |      11561.6  |               38.631 |      0.751 |

`r2_log`, `mae_log`, `rmse_log` are on the log scale the model trains on; `mae_riders` is in weekday entries; `median_abs_pct_err` is the typical miss in percent; `spearman` is rank agreement (what matters for ranking sites).

## Where avg_access_exact goes wrong (held-out predictions; bias in log units, + = over-predicted)

|                             |   stations |   bias_log |   mean_abs_error_log |
|:----------------------------|-----------:|-----------:|---------------------:|
| ('size', 'quietest 25%')    |        106 |      0.457 |                0.516 |
| ('size', '25-50%')          |        106 |      0.096 |                0.353 |
| ('size', '50-75%')          |        106 |     -0.083 |                0.291 |
| ('size', 'busiest 25%')     |        106 |     -0.49  |                0.581 |
| ('lines', '1 line')         |        237 |      0.07  |                0.378 |
| ('lines', '2 lines')        |        130 |      0.133 |                0.429 |
| ('lines', '3-4 lines')      |         38 |     -0.474 |                0.556 |
| ('lines', '5+ lines')       |         19 |     -0.95  |                0.95  |
| ('borough', 'Bronx')        |         68 |      0.002 |                0.317 |
| ('borough', 'Brooklyn')     |        155 |      0.019 |                0.39  |
| ('borough', 'Manhattan')    |        121 |     -0.024 |                0.468 |
| ('borough', 'Queens')       |         80 |     -0.03  |                0.574 |
| ('year', 'open < 300 days') |         11 |      0.562 |                0.675 |
| ('year', 'open all year')   |        413 |     -0.02  |                0.429 |

Worst misses:

| station_complex                                                      | kind            | borough   |   weekday_riders |   predicted |   log_error |
|:---------------------------------------------------------------------|:----------------|:----------|-----------------:|------------:|------------:|
| Jackson Hts-Roosevelt Av/74 St-Broadway (7,E,F,M,R)                  | under-predicted | Queens    |            45235 |        6831 |      -1.89  |
| Times Sq-42 St/Port Authority Bus Terminal (1,2,3,7,A,C,E,N,Q,R,W,S) | under-predicted | Manhattan |           147887 |       23990 |      -1.819 |
| Grand Central-42 St (4,5,6,7,S)                                      | under-predicted | Manhattan |           119396 |       28973 |      -1.416 |
| Bedford Av (L)                                                       | under-predicted | Brooklyn  |            26849 |        6692 |      -1.389 |
| Junction Blvd (7)                                                    | under-predicted | Queens    |            20537 |        5204 |      -1.373 |
| 14 St-Union Sq (4,5,6,L,N,Q,R,W)                                     | under-predicted | Manhattan |            74263 |       19279 |      -1.349 |
| Jamaica Center-Parsons/Archer (E,J,Z)                                | under-predicted | Queens    |            23189 |        6396 |      -1.288 |
| Sutphin Blvd-Archer Av-JFK Airport (E,J,Z)                           | under-predicted | Queens    |            22859 |        6307 |      -1.288 |
| Mets-Willets Point (7)                                               | under-predicted | Queens    |             6127 |        1703 |      -1.28  |
| 34 St-Herald Sq (B,D,F,M,N,Q,R,W)                                    | under-predicted | Manhattan |            80826 |       22535 |      -1.277 |
| 21 St (G)                                                            | over-predicted  | Queens    |             1494 |        7324 |       1.589 |
| Broad Channel (A,S)                                                  | over-predicted  | Queens    |              207 |        1017 |       1.588 |
| Park Pl (S)                                                          | over-predicted  | Brooklyn  |             1324 |        6389 |       1.573 |
| Beach 105 St (A,S)                                                   | over-predicted  | Queens    |              215 |         956 |       1.488 |
| Bowery (J,Z)                                                         | over-predicted  | Manhattan |             2875 |       12003 |       1.429 |
| Broad St (J,Z)                                                       | over-predicted  | Manhattan |             4736 |       16773 |       1.264 |
| 3 Av (L)                                                             | over-predicted  | Manhattan |             5320 |       18471 |       1.245 |
| Rector St (R,W)                                                      | over-predicted  | Manhattan |             4117 |       12852 |       1.138 |
| City Hall (R,W)                                                      | over-predicted  | Manhattan |             4045 |       12419 |       1.122 |
| 75 Av (E,F)                                                          | over-predicted  | Queens    |             2491 |        7556 |       1.109 |

## Most important features (avg_access_exact, permutation on held-out neighborhoods)

| feature                   |   rmse_increase_log |
|:--------------------------|--------------------:|
| nearest_other_station_m   |               0.042 |
| ex_retail_floor_m2        |               0.032 |
| net_jobs_30min            |               0.03  |
| net_reach_30min           |               0.018 |
| other_stations_1km        |               0.016 |
| share_commute_drive_alone |               0.015 |
| retail_floor_m2           |               0.013 |
| ex_floor_area_ratio       |               0.01  |
| ex_floor_area_m2          |               0.01  |
| km_to_midtown             |               0.006 |
| share_under18             |               0.006 |
| bus_routes                |               0.004 |
| ex_com_floor_m2           |               0.004 |
| industrial_floor_m2       |               0.004 |
| share_no_vehicle          |               0.004 |

## Ablation by feature group (avg_access_exact, all features R² = 0.661)

| group                         |   features |   r2_without |   drop_in_r2 |   r2_group_only |
|:------------------------------|-----------:|-------------:|-------------:|----------------:|
| nearby stations (competition) |          2 |        0.588 |        0.072 |           0.183 |
| subway network                |          2 |        0.624 |        0.036 |           0.493 |
| income, cars, commuting (ACS) |         19 |        0.649 |        0.012 |           0.478 |
| people & jobs (Census, LODES) |          4 |        0.657 |        0.004 |           0.382 |
| neighborhood type             |          1 |        0.658 |        0.002 |          -0.015 |
| students                      |          7 |        0.659 |        0.001 |           0.141 |
| destinations                  |         14 |        0.659 |        0.001 |           0.282 |
| night-light trend (VIIRS)     |         17 |        0.66  |        0.001 |           0.271 |
| distance to Midtown/downtown  |          2 |        0.66  |        0.001 |           0.437 |
| bus service                   |         10 |        0.66  |        0     |           0.31  |
| borough & area                |          5 |        0.661 |       -0     |           0.307 |
| street network                |          5 |        0.661 |       -0     |           0.134 |
| night light 2025              |          5 |        0.663 |       -0.002 |           0.174 |
| other rail                    |         11 |        0.664 |       -0.004 |           0.354 |
| land use & buildings (PLUTO)  |         25 |        0.665 |       -0.005 |           0.45  |

## Back-tests: recent stations held out and predicted as if new

Total weekday riders of the held-out stations; error = predicted / actual - 1.

| model            |   34 St-Hudson Yards (2015) |   Second Avenue Subway (2017) |
|:-----------------|----------------------------:|------------------------------:|
| avg_access       |                         -38 |                           -23 |
| avg_access_exact |                         -25 |                           -15 |
| drm              |                          32 |                           -66 |
| drm_access       |                          50 |                           -39 |
| drm_access_exact |                          36 |                           -38 |
| drm_exact        |                          36 |                           -65 |
| linear_access    |                         -13 |                           -21 |
| rf               |                         -49 |                             0 |
| rf_access        |                         -55 |                           -24 |
| rf_net           |                         -54 |                           -63 |

Second Avenue Subway station by station (avg_access_exact):

| station_complex   |   weekday_riders |   predicted |
|:------------------|-----------------:|------------:|
| 72 St (Q)         |            24817 |       17610 |
| 86 St (Q)         |            19537 |       19285 |
| 96 St (Q)         |            14176 |       12731 |

## Closures (11 stations open fewer than 300 days in 2025)

| model                              |   r2_log |   rmse_log |   median_abs_pct_err |   spearman |
|:-----------------------------------|---------:|-----------:|---------------------:|-----------:|
| avg_access_exact_scored_full_year  |    0.604 |      0.571 |               31.007 |      0.778 |
| avg_access_exact_trained_full_year |    0.625 |      0.556 |               30.433 |      0.787 |

## Top 15 candidate hexagons by new riders

Eligible = not a park/airport/cemetery neighborhood, at most half unbuildable land, not Staten Island (no training stations there). New riders = predicted riders x share of the 800 m walk area not already within 800 m of the subway, LIRR, Metro-North or PATH.

| hex_id   | borough   | ntaname                             |   predicted_riders |   uncovered_share_any_rail |   new_riders |   near_any_proposal |
|:---------|:----------|:------------------------------------|-------------------:|---------------------------:|-------------:|--------------------:|
| r018c033 | Brooklyn  | Marine Park-Mill Basin-Bergen Beach |               9920 |                      1     |         9920 |                   1 |
| r056c042 | Bronx     | Co-op City                          |               9753 |                      1     |         9753 |                   0 |
| r037c039 | Queens    | Corona                              |               7925 |                      0.997 |         7901 |                   0 |
| r041c025 | Manhattan | Hell's Kitchen                      |               8624 |                      0.865 |         7460 |                   0 |
| r037c027 | Manhattan | Murray Hill-Kips Bay                |              21009 |                      0.354 |         7437 |                   0 |
| r024c038 | Brooklyn  | Spring Creek-Starrett City          |               7073 |                      1     |         7073 |                   0 |
| r041c036 | Queens    | East Elmhurst                       |               6336 |                      1     |         6336 |                   0 |
| r040c037 | Queens    | Jackson Heights                     |               6368 |                      0.915 |         5827 |                   0 |
| r024c033 | Brooklyn  | East Flatbush-Rugby                 |               5929 |                      0.975 |         5781 |                   1 |
| r024c032 | Brooklyn  | East Flatbush-Rugby                 |               5738 |                      0.983 |         5640 |                   1 |
| r039c042 | Queens    | Flushing-Willets Point              |               6324 |                      0.87  |         5502 |                   0 |
| r042c032 | Queens    | Old Astoria-Hallets Point           |               7182 |                      0.765 |         5494 |                   0 |
| r058c042 | Bronx     | Co-op City                          |               5681 |                      0.961 |         5459 |                   0 |
| r019c032 | Brooklyn  | Flatlands                           |               5439 |                      1     |         5439 |                   1 |
| r040c038 | Queens    | East Elmhurst                       |               5961 |                      0.889 |         5299 |                   0 |

# Ranges instead of single numbers: QRF and conformal intervals (2026-11-29)

Scoring model **avg_access_exact** (144 features). 90% ranges on the log scale, whole neighborhoods held out (5 folds), calibrated on inner held-out neighborhoods only (nested). The most novel 20% are the stations least like any training station from another neighborhood.

## Which ranges are honest?

| method                       | calibrated   |   coverage |   coverage_most_novel_20pct |   median_width_log |   median_ratio_hi_lo |   width_ratio_novel_vs_rest |   interval_score |   chosen |
|:-----------------------------|:-------------|-----------:|----------------------------:|-------------------:|---------------------:|----------------------------:|-----------------:|---------:|
| tree spread                  | False        |      0.899 |                       0.871 |              1.978 |                7.227 |                       1.274 |            2.59  |        0 |
| QRF                          | False        |      0.903 |                       0.859 |              2.044 |                7.722 |                       1.21  |            2.666 |        0 |
| conformal x novelty          | True         |      0.913 |                       0.941 |              1.869 |                6.484 |                       1.604 |            2.394 |        1 |
| CQR (QRF, conformalized)     | True         |      0.906 |                       0.859 |              2.085 |                8.044 |                       1.207 |            2.674 |        0 |
| CQR around the scoring model | True         |      0.903 |                       0.847 |              2.029 |                7.608 |                       1.208 |            2.572 |        0 |

`median_ratio_hi_lo` = typical high end / low end (e.g. 6 means 2,000-12,000). `interval_score` (lower is better) = width plus a penalty for each miss. Chosen for candidates: **conformal x novelty** (the lowest interval score with coverage >= 88% overall and >= 85% on the most novel stations).

QRF median as a point prediction: R² 0.607 (one shuffle; the scoring model is in summary.md). The QRF is used for ranges, not for the prediction itself.

## Recommended sites (12)

In the top 20 both by expected new riders and by cautious new riders (low end of the range x share of the walk area not near rail), and inside the training range.

| verdict     |   rank_expected |   rank_cautious | borough   | ntaname                             |   predicted_riders |   riders_lo90_final |   riders_hi90_final |   new_riders_cautious |   need_pct_night |   pick |
|:------------|----------------:|----------------:|:----------|:------------------------------------|-------------------:|--------------------:|--------------------:|----------------------:|-----------------:|-------:|
| recommended |               3 |               1 | Queens    | Corona                              |               7925 |                3474 |               18077 |                  3464 |               99 |      3 |
| recommended |              12 |               2 | Queens    | Old Astoria-Hallets Point           |               7182 |                3558 |               14495 |                  2722 |               94 |     10 |
| recommended |               8 |               3 | Queens    | Jackson Heights                     |               6368 |                2871 |               14120 |                  2627 |               97 |    nan |
| recommended |               5 |               4 | Manhattan | Murray Hill-Kips Bay                |              21009 |                7231 |               61037 |                  2560 |               95 |      5 |
| recommended |              15 |               4 | Queens    | East Elmhurst                       |               5961 |                2880 |               12338 |                  2560 |               97 |    nan |
| recommended |              10 |               6 | Brooklyn  | East Flatbush-Rugby                 |               5738 |                2564 |               12839 |                  2520 |               96 |    nan |
| recommended |               9 |               7 | Brooklyn  | East Flatbush-Rugby                 |               5929 |                2559 |               13735 |                  2495 |               92 |      8 |
| recommended |               1 |               8 | Brooklyn  | Marine Park-Mill Basin-Bergen Beach |               9920 |                2391 |               41149 |                  2391 |               55 |      1 |
| recommended |              16 |               9 | Bronx     | Belmont                             |               7298 |                2980 |               17871 |                  2149 |              100 |    nan |
| recommended |              18 |              10 | Brooklyn  | East Flatbush-Rugby                 |               5143 |                2122 |               12461 |                  2122 |               79 |    nan |
| recommended |              19 |              12 | Bronx     | Claremont Village-Claremont (East)  |               5623 |                2334 |               13540 |                  2105 |              100 |    nan |
| recommended |              11 |              15 | Queens    | Flushing-Willets Point              |               6324 |                2352 |               16998 |                  2046 |               99 |      9 |

## Promising but uncertain (8)

Top 20 by expected new riders only: the model's middle estimate is high, but the low end is not, or the site is unlike any training station. Worth a closer study before committing.

| verdict                 |   rank_expected |   rank_cautious | borough   | ntaname                          |   predicted_riders |   riders_lo90_final |   riders_hi90_final |   new_riders_cautious |   need_pct_night |   pick |
|:------------------------|----------------:|----------------:|:----------|:---------------------------------|-------------------:|--------------------:|--------------------:|----------------------:|-----------------:|-------:|
| promising but uncertain |               2 |             105 | Bronx     | Co-op City                       |               9753 |                1000 |               95029 |                  1000 |               54 |      2 |
| promising but uncertain |               4 |             196 | Manhattan | Hell's Kitchen                   |               8624 |                 766 |               97031 |                   663 |               80 |      4 |
| promising but uncertain |               6 |             259 | Brooklyn  | Spring Creek-Starrett City       |               7073 |                 474 |              105405 |                   474 |                6 |      6 |
| promising but uncertain |               7 |              64 | Queens    | East Elmhurst                    |               6336 |                1217 |               32979 |                  1217 |               44 |      7 |
| promising but uncertain |              13 |              61 | Bronx     | Co-op City                       |               5681 |                1293 |               24949 |                  1243 |               79 |    nan |
| promising but uncertain |              14 |              22 | Brooklyn  | Flatlands                        |               5439 |                1742 |               16976 |                  1742 |               70 |    nan |
| promising but uncertain |              17 |              30 | Queens    | Forest Hills                     |               5443 |                1702 |               17405 |                  1644 |               48 |    nan |
| promising but uncertain |              20 |              28 | Queens    | Astoria (North)-Ditmars-Steinway |               5017 |                1659 |               15173 |                  1659 |               44 |    nan |

Full table: `final_ranking.csv` (every eligible candidate). `need_pct_*` = percentile of the Transit Gap Score need (gap_score.py); `pick` = order in the one-at-a-time picks.

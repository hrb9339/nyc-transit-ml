# Gradient boosting vs Random Forest (2026-11-28)

Best GBM variant (lowest held-out-neighborhood RMSE): **gbm**, against the best Random Forest variant from `model_ridership.py`: **rf**. Both are scored on the same neighborhood-holdout fold (the first of the 3 shuffles), so the two sets of predictions are for the same held-out stations.

## Held-out neighborhoods (5 folds by NTA, mean of 3 shuffles)

| model       | scheme             |   r2_log |   mae_log |   rmse_log |   mae_riders |   rmse_riders |   median_abs_pct_err |   spearman |   r2_log_sd |
|:------------|:-------------------|---------:|----------:|-----------:|-------------:|--------------:|---------------------:|-----------:|------------:|
| gbm_no_stud | neighborhood_5fold |    0.533 |     0.504 |      0.667 |      5057.32 |       12285.7 |               36.662 |      0.738 |       0.031 |
| gbm         | neighborhood_5fold |    0.551 |     0.5   |      0.655 |      4977.19 |       12050.6 |               36.975 |      0.742 |       0.028 |
| gbm_walk    | neighborhood_5fold |    0.506 |     0.528 |      0.687 |      5117.94 |       11933.9 |               38.673 |      0.714 |       0.015 |
| gbm_both    | neighborhood_5fold |    0.53  |     0.513 |      0.67  |      5035.38 |       12007.5 |               37.283 |      0.737 |       0.018 |

## Bias by station group (log scale; positive = over-predicted, negative = under-predicted)

A hub station is one whose name lists 3+ subway lines -- a free proxy for network centrality, not a feature given to either model. If boosting's residual-fitting really does fix the Random Forest's shrinkage toward the mean, `gbm_bias` on hub stations should sit much closer to 0 than `rf_bias` does, while `non-hub` stays about the same between the two.

| group          |   stations |   rf_bias |   rf_mae |   gbm_bias |   gbm_mae |
|:---------------|-----------:|----------:|---------:|-----------:|----------:|
| hub (3+ lines) |         57 |    -0.725 |    0.781 |     -0.753 |     0.804 |
| non-hub        |        367 |     0.137 |    0.446 |      0.129 |     0.432 |

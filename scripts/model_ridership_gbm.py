"""Gradient boosting vs Random Forest: does correcting residuals one tree at a time
fix the shrinkage-to-mean that hurts transfer hubs in the Random Forest model?

Same data, same features, same neighborhood/borough holdout as scripts/model_ridership.py
(imported from there, nothing here is re-derived). The only thing that changes is the
estimator: HistGradientBoostingRegressor instead of RandomForestRegressor, for both the
hexagon feature set and the 800 m walk-area set.

Why this might matter: a Random Forest predicts every station as the average of the
training stations that land in its leaves, which pulls busy hub stations down and quiet
ones up toward the middle (see data/model/results/summary.md and
notebooks/01_baseline_random_forest.ipynb, "failure analysis": Times Sq, Grand Central
and the other 5+-line stations are under-predicted by roughly half). Boosting instead
fits each new tree to what the previous trees got wrong, so it keeps correcting outliers
rather than averaging them away. If that story is right, boosting should beat the
Random Forest mainly on hub stations (3+ subway lines, read off the station name) and be
roughly tied everywhere else -- not just win on the overall average.

Writes data/model/results/:
  gbm_cv_metrics.csv       same metrics as cv_metrics.csv, for the GBM variants
  gbm_vs_rf_by_group.csv   bias and error of the best GBM vs. the best RF, hub vs non-hub
  gbm_summary.md           the above in one page
Usage:  python scripts/model_ridership.py       (first, if data/model/results/ is empty)
        python scripts/model_ridership_gbm.py
"""

from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from features_common import DATA, MODEL_DIR
from model_ridership import REPEATS, SEED, STATION_COLS, STUDENT_COLS, cross_validate, load, metrics

MODEL = MODEL_DIR
OUT = MODEL / "results"


def gbm():
    # Histogram gradient boosting handles the long-tailed, mixed-scale features without
    # the log/standardize pipeline the linear models need, and it copes with missing
    # values on its own, so there's no imputer to second-guess. Shallow, slow-learning
    # trees (small max_leaf_nodes, low learning_rate) with early stopping, because 424
    # rows and 120+ features will overfit a boosted model fast otherwise.
    return HistGradientBoostingRegressor(
        random_state=SEED, learning_rate=0.05, max_iter=500, max_leaf_nodes=15,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20)


def specs_for(feats, ws_feats):
    no_stud = [f for f in feats if f not in STUDENT_COLS]
    specs = {"gbm_no_stud": (gbm(), no_stud), "gbm": (gbm(), feats)}
    if ws_feats:
        boro = [f for f in feats if f.startswith("boro_")]
        walk = ws_feats + STATION_COLS + boro
        specs |= {"gbm_walk": (gbm(), walk), "gbm_both": (gbm(), feats + ws_feats)}
    return specs


def hub_lines(station_complex):
    # Station names list every route they serve in parentheses, e.g. "Jackson
    # Hts-Roosevelt Av (7,E,F,M,R)" -- counting the commas is a free stand-in for "how
    # many lines meet here" without building a real network-topology feature.
    routes = station_complex.str.extract(r"\(([^)]*)\)")[0]
    return routes.str.count(",") + 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rf_oof_path, rf_cv_path = OUT / "oof_predictions.csv", OUT / "cv_metrics.csv"
    if not (rf_oof_path.exists() and rf_cv_path.exists()):
        raise SystemExit("run scripts/model_ridership.py first -- need its RF predictions to compare against")

    train, cand, feats, ws_feats = load()
    y = train.log_weekday_riders.to_numpy()
    specs = specs_for(feats, ws_feats)
    print(f"{len(train)} stations, {len(specs)} GBM variants "
          f"({len(feats)} hexagon features, {len(ws_feats)} 800 m walk features)")

    # ---- same cross-validation scheme as model_ridership.py, so the comparison is fair
    schemes = {
        **{f"neighborhood_5fold_s{s}": (GroupKFold(n_splits=5, shuffle=True, random_state=s), train.nta2020)
           for s in range(REPEATS)},
        "leave_one_borough_out": (LeaveOneGroupOut(), train.borough),
    }
    rows, oof_main = [], None
    for scheme, (splitter, groups) in schemes.items():
        oof = cross_validate(train, specs, y, splitter, groups)
        if scheme == "neighborhood_5fold_s0":
            oof_main = oof
        for name, p in oof.items():
            rows.append({"scheme": scheme, "model": name, **metrics(y, p)})
        print(f"  {scheme}: done")
    runs = pd.DataFrame(rows)
    runs["scheme"] = runs.scheme.str.replace(r"_s\d+$", "", regex=True)
    cv = runs.groupby(["scheme", "model"], sort=False).mean().reset_index()
    cv["r2_log_sd"] = runs.groupby(["scheme", "model"], sort=False).r2_log.std().values
    cv.round(4).to_csv(OUT / "gbm_cv_metrics.csv", index=False)

    nb = cv[cv.scheme == "neighborhood_5fold"].set_index("model")
    best_gbm = nb.sort_values("rmse_log").index[0]
    print(f"  best GBM variant: {best_gbm}")

    # ---- does it actually fix the hub shrinkage, station by station?
    # The Random Forest's held-out predictions for this exact same fold split are
    # already on disk (model_ridership.py writes them for "neighborhood_5fold_s0"), so
    # there's no need to retrain the forest here.
    rf_oof = pd.read_csv(rf_oof_path, dtype={"station_complex_id": str})
    rf_cv = pd.read_csv(rf_cv_path)
    best_rf = rf_cv[(rf_cv.scheme == "neighborhood_5fold") & rf_cv.model.str.startswith("rf")] \
        .sort_values("rmse_log").model.iloc[0]

    compare = train[["station_complex_id", "station_complex", "borough", "weekday_riders"]].copy()
    compare["lines"] = hub_lines(compare.station_complex)
    compare["group"] = np.where(compare.lines >= 3, "hub (3+ lines)", "non-hub")
    compare["log_actual"] = y
    rf_pred_riders = dict(zip(rf_oof.station_complex_id, rf_oof[f"pred_{best_rf}"]))
    compare["log_pred_rf"] = np.log1p(compare.station_complex_id.map(rf_pred_riders))
    compare["log_pred_gbm"] = oof_main[best_gbm]
    compare["rf_error"] = compare.log_pred_rf - compare.log_actual
    compare["gbm_error"] = compare.log_pred_gbm - compare.log_actual

    by_group = compare.groupby("group").agg(
        stations=("station_complex", "count"),
        rf_bias=("rf_error", "mean"), rf_mae=("rf_error", lambda e: e.abs().mean()),
        gbm_bias=("gbm_error", "mean"), gbm_mae=("gbm_error", lambda e: e.abs().mean())).round(3)
    by_group.to_csv(OUT / "gbm_vs_rf_by_group.csv")

    fmt = lambda df: df.round(3).to_markdown()
    lines_out = [
        f"# Gradient boosting vs Random Forest ({date.today().isoformat()})",
        "",
        f"Best GBM variant (lowest held-out-neighborhood RMSE): **{best_gbm}**, against the best Random "
        f"Forest variant from `model_ridership.py`: **{best_rf}**. Both are scored on the same "
        "neighborhood-holdout fold (the first of the 3 shuffles), so the two sets of predictions are for "
        "the same held-out stations.",
        "",
        "## Held-out neighborhoods (5 folds by NTA, mean of 3 shuffles)",
        "", fmt(nb), "",
        "## Bias by station group (log scale; positive = over-predicted, negative = under-predicted)",
        "",
        "A hub station is one whose name lists 3+ subway lines -- a free proxy for network centrality, "
        "not a feature given to either model. If boosting's residual-fitting really does fix the Random "
        "Forest's shrinkage toward the mean, `gbm_bias` on hub stations should sit much closer to 0 than "
        "`rf_bias` does, while `non-hub` stays about the same between the two.",
        "", fmt(by_group), "",
    ]
    (OUT / "gbm_summary.md").write_text("\n".join(lines_out), encoding="utf-8")

    print("\nHeld-out neighborhoods:")
    print(nb[["r2_log", "mae_log", "rmse_log", "mae_riders", "median_abs_pct_err", "spearman"]].round(3).to_string())
    print(f"\nBias by group (RF = {best_rf}, GBM = {best_gbm}):")
    print(by_group.to_string())
    print(f"\nwrote {OUT.relative_to(DATA.parent)}/: gbm_cv_metrics.csv, gbm_vs_rf_by_group.csv, gbm_summary.md")


if __name__ == "__main__":
    main()

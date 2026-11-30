"""results.csv: the project's two main results in one file.

Every row has a `table` column saying which result it belongs to:

  table = model_comparison   one row per model (27): what kind of model it is, which features it
                             sees, its held-out scores and its back-tests on real new stations.
                             From cv_metrics.csv and backtests.csv (scripts/model_ridership.py).
  table = site_prediction    one row per candidate site (hexagon without a station): predicted
                             riders, its 90% range, new riders, ranks and the final verdict.
                             From final_ranking.csv (scripts/uncertainty_qrf.py).

Columns that don't apply to a row are left empty. Filter on `table` to get one result, e.g. in pandas:
    pd.read_csv("results.csv").query("table == 'model_comparison'").dropna(axis=1, how="all")

Usage:   python scripts/make_results.py   (after model_ridership.py and uncertainty_qrf.py)
"""

import pandas as pd

from features_common import ROOT
from model_ridership import SCORING_MODEL
from modeling import OUT

# What each model is, in plain words: (model type, features it sees, uses service level?)
MODELS = {
    "mean": ("Mean (baseline): the average station for everyone", "none", False),
    "people": ("One-feature linear (baseline)", "residents + jobs + students in the hexagon", False),
    "linear": ("Ridge regression", "hexagon features", False),
    "rf_no_stud": ("Random forest", "hexagon features without students", False),
    "rf": ("Random forest", "hexagon features", False),
    "people_walk": ("One-feature linear (baseline)", "residents + jobs + students within an 800 m walk", False),
    "linear_walk": ("Ridge regression", "800 m walk-area features", False),
    "rf_walk": ("Random forest", "800 m walk-area features", False),
    "rf_both": ("Random forest", "hexagon + walk-area features", False),
    "floor_area_walk": ("One-feature linear (baseline)", "building floor area within an 800 m walk", False),
    "gbm": ("Gradient boosting", "hexagon features", False),
    "gbm_walk": ("Gradient boosting", "800 m walk-area features", False),
    "linear_net": ("Ridge regression", "hexagon + network position and service", True),
    "rf_net": ("Random forest", "hexagon + network position and service", True),
    "linear_walk_net": ("Ridge regression", "walk-area + network position and service", True),
    "rf_walk_net": ("Random forest", "walk-area + network position and service", True),
    "drm": ("Direct ridership model (ridge on ~10 inputs)", "walk-area people, service, access, location", True),
    "rf_access": ("Random forest", "hexagon + network access (no service level)", False),
    "linear_access": ("Ridge regression", "hexagon + network access (no service level)", False),
    "drm_access": ("Direct ridership model (ridge on ~10 inputs)", "walk-area people, access, location", False),
    "avg_access": ("Random forest + ridge, averaged", "hexagon + network access (no service level)", False),
    "people_walk_exact": ("One-feature linear (baseline)", "people within an 800 m walk, exact counts", False),
    "linear_walk_exact": ("Ridge regression", "exact walk-area features", False),
    "rf_walk_exact": ("Random forest", "exact walk-area features", False),
    "avg_access_exact": ("Random forest + ridge, averaged",
                         "hexagon + network access + exact walk-area counts (144 features)", False),
    "drm_exact": ("Direct ridership model (ridge on ~10 inputs)", "exact walk-area people, service, access, location",
                  True),
    "drm_access_exact": ("Direct ridership model (ridge on ~10 inputs)", "exact walk-area people, access, location",
                         False),
}


def model_rows():
    cv = pd.read_csv(OUT / "cv_metrics.csv")
    nb = cv[cv.scheme == "neighborhood_5fold"].set_index("model")
    bo = cv[cv.scheme == "leave_one_borough_out"].set_index("model")
    bt = pd.read_csv(OUT / "backtests.csv").pivot(index="model", columns="event", values="error_pct")
    sas = next((c for c in bt.columns if c.startswith("Second Avenue")), None)
    hy = next((c for c in bt.columns if "Hudson Yards" in c), None)
    rows = []
    for order, m in enumerate(nb.index, 1):
        kind, feats, service = MODELS.get(m, ("", "", None))
        rows.append({
            "table": "model_comparison", "model": m, "model_order": order, "model_type": kind, "features": feats,
            "uses_service_level": service,
            "r2_log_neighborhoods": nb.at[m, "r2_log"],
            "r2_log_boroughs": bo.at[m, "r2_log"] if m in bo.index else None,
            "median_pct_error_neighborhoods": round(nb.at[m, "median_abs_pct_err"], 1),
            "spearman_neighborhoods": nb.at[m, "spearman"],
            "backtest_second_ave_pct": bt.at[m, sas] if sas and m in bt.index else None,
            "backtest_hudson_yards_pct": bt.at[m, hy] if hy and m in bt.index else None,
            "chosen_for_scoring": m == SCORING_MODEL,
        })
    return pd.DataFrame(rows)


def site_rows():
    f = pd.read_csv(OUT / "final_ranking.csv", keep_default_na=False, na_values=[""])
    out = pd.DataFrame({
        "table": "site_prediction", "hex_id": f.hex_id, "borough": f.borough, "neighborhood": f.ntaname,
        "predicted_riders": f.predicted_riders, "riders_low_90": f.riders_lo90_final, "riders_high_90": f.riders_hi90_final,
        "new_riders": f.new_riders, "new_riders_cautious": f.new_riders_cautious,
        "rank_expected": f.rank_expected, "rank_cautious": f.rank_cautious,
        "verdict": f.verdict.fillna(""), "need_pctile_night": f.need_pct_night, "need_pctile_day": f.need_pct_day,
        "outside_training_range": f.out_of_range.astype(bool),
    })
    return out.sort_values(["rank_cautious", "rank_expected"])


def main():
    models, sites = model_rows(), site_rows()
    res = pd.concat([models, sites], ignore_index=True)
    res.to_csv(ROOT / "results.csv", index=False)
    print(f"wrote results.csv: {len(models)} models, {len(sites)} candidate sites "
          f"({(sites.verdict == 'recommended').sum()} recommended, "
          f"{(sites.verdict == 'promising but uncertain').sum()} promising but uncertain)")


if __name__ == "__main__":
    main()

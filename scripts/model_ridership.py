"""Ridership model runner: every experiment so far, scored with the shared protocol in
scripts/modeling.py, logged to data/model/results/experiments.csv, and the best Random
Forest used to score the candidate hexagons.

Experiments (each adds one thing; names are the `model` column in the results):

  baselines     mean          predict the average station (the floor)
                people        log(residents + jobs + students in the hexagon), 1 feature
                linear        ridge on every hexagon feature (log-transformed, standardized)
  forest        rf_no_stud    Random Forest on the hexagon features without students
                rf            Random Forest on the hexagon features
  walk_area     people_walk   the 1-feature baseline on what is within an 800 m walk
                linear_walk   ridge on the walk-area features
                rf_walk       Random Forest on the walk-area features
                rf_both       Random Forest on hexagon + walk-area features
  (more experiments: network features etc. are added below as they are built)

Writes data/model/results/:
  cv_metrics.csv             one row per model and holdout scheme (this run)
  experiments.csv            the running log of every experiment (all runs)
  oof_predictions.csv        each station's held-out prediction from every model
  importance.csv             permutation importance (best Random Forest)
  failure_analysis.csv       bias by station size, lines served, borough, closure; worst misses
  candidate_predictions.csv  predicted and new riders for every candidate hexagon, ranked
  summary.md                 all of the above on one page
  ablation.csv               (--ablation) R² without / with only each feature group
Usage:   python scripts/model_ridership.py [--ablation]
"""

import argparse
from datetime import date

import numpy as np
import pandas as pd

from features_common import DATA
# Re-exported for scripts that import them from here (model_ridership_gbm.py).
from modeling import (OUT, REPEATS, SAS, SEED, STATION_COLS, STUDENT_COLS, ablation, backtest,  # noqa: F401
                      MIN_DAYS, average, best_model, cross_validate, evaluate, failure_analysis, gbm, importance, load,
                      load_data, log_experiment, log_linear, log_linear_on, mean_model, metrics, people, rf,
                      score_candidates)


def experiments(d):
    """{experiment: {model: (estimator, columns)}}"""
    hexf = d.sets["hex"]
    ex = {
        "baselines": {"mean": (mean_model(), hexf),
                      "people": (people(["population", "jobs", "students"]), hexf),
                      "linear": (log_linear(), hexf)},
        "forest": {"rf_no_stud": (rf(), d.sets["hex_no_students"]), "rf": (rf(), hexf)},
    }
    if "walk" in d.sets:
        walk = d.sets["walk"]
        ex["walk_area"] = {"people_walk": (people(["ws_population", "ws_jobs", "ws_students"]), walk),
                           "linear_walk": (log_linear(), walk), "rf_walk": (rf(), walk),
                           "rf_both": (rf(), d.sets["hex+walk"])}
        # The proposal's floor-area baseline: riders follow building floor area within walking distance.
        ex["floor_area"] = {"floor_area_walk": (people(["ws_floor_area_m2"]), walk)}
        ex["boosting"] = {"gbm": (gbm(), hexf), "gbm_walk": (gbm(), walk)}
    if "hex+net" in d.sets:
        ex["network"] = {"linear_net": (log_linear(), d.sets["hex+net"]), "rf_net": (rf(), d.sets["hex+net"])}
        if "walk+net" in d.sets:
            ex["network"] |= {"linear_walk_net": (log_linear(), d.sets["walk+net"]),
                              "rf_walk_net": (rf(), d.sets["walk+net"])}
            # Direct ridership model (transport-planning literature): log riders on people and jobs in
            # the walk area, service, competition and location, all log-linear, a handful of terms.
            ex["direct_ridership"] = {"drm": (log_linear_on(DRM_COLS), DRM_COLS)}
        # Access only: where the station sits in the network (what can be reached in 30 minutes), without
        # its service level (routes, trains/hour, transfer), which follows demand and is unknown for a new
        # station. These are the models that can score candidate sites.
        access = d.sets["hex"] + ACCESS_COLS
        ex["network_access"] = {"rf_access": (rf(), access), "linear_access": (log_linear(), access),
                                "drm_access": (log_linear_on(DRM_ACCESS), DRM_ACCESS),
                                # forest and ridge make different errors; their average beats both
                                "avg_access": (average(rf=rf(), linear=log_linear()), access)}
    if "walk_exact" in d.sets:
        # Walk areas counted from Census blocks and tax lots instead of carried over from hexagons.
        we = d.sets["walk_exact"]
        ex["exact_walk"] = {"people_walk_exact": (people(["ex_population", "ex_jobs", "ws_students"]), we),
                            "linear_walk_exact": (log_linear(), we), "rf_walk_exact": (rf(), we)}
        if "hex+access+exact" in d.sets:
            ae = d.sets["hex+access+exact"]
            ex["exact_walk"] |= {
                "avg_access_exact": (average(rf=rf(), linear=log_linear()), ae),
                "drm_exact": (log_linear_on(DRM_EXACT), DRM_EXACT),
                "drm_access_exact": (log_linear_on(DRM_ACCESS_EXACT), DRM_ACCESS_EXACT)}
    return ex


SERVICE_COLS = ["net_routes", "net_stations", "net_transfer", "net_peak_trains_hr", "net_daily_trains"]
ACCESS_COLS = ["net_reach_30min", "net_jobs_30min"]
DRM_COLS = ["ws_population", "ws_jobs", "ws_students", "ws_retail_floor_m2", "net_peak_trains_hr", "net_routes",
            "net_transfer", "net_jobs_30min", "nearest_other_station_m", "km_to_midtown"]
DRM_ACCESS = [c for c in DRM_COLS if c not in SERVICE_COLS]
EXACT_SWAP = {"ws_population": "ex_population", "ws_jobs": "ex_jobs", "ws_retail_floor_m2": "ex_retail_floor_m2"}
DRM_EXACT = [EXACT_SWAP.get(c, c) for c in DRM_COLS]
DRM_ACCESS_EXACT = [EXACT_SWAP.get(c, c) for c in DRM_ACCESS]
# The model that scores candidate sites: the best held-out model that uses no service-level feature
# (see the network_access experiment and the back-tests in summary.md for why). With the exact walk-area
# counts (features_catchment_exact.py) it improves on every metric and both back-tests; without them
# (data not built) the runner falls back to avg_access.
SCORING_MODEL = "avg_access_exact"
FALLBACK_SCORING_MODEL = "avg_access"
HUDSON_YARDS = {"471": "34 St-Hudson Yards (7)"}   # 7 line extension, opened 2015-09-13
BACKTEST_MODELS = ["rf", "rf_net", "drm", "rf_access", "linear_access", "drm_access", "avg_access",
                   "drm_exact", "drm_access_exact", "avg_access_exact"]


def scoring_model(specs):
    """Name of the model used to score candidates: SCORING_MODEL if its data exist, else the fallback."""
    return SCORING_MODEL if SCORING_MODEL in specs else FALLBACK_SCORING_MODEL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation", action="store_true", help="also run the feature-group ablation (slow)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    d = load_data()
    train, y = d.train, d.y
    print(f"{len(train)} stations, {train.nta2020.nunique()} neighborhoods; feature sets: "
          + ", ".join(f"{k} ({len(v)})" for k, v in d.sets.items()))

    ex = experiments(d)
    specs = {m: s for e in ex.values() for m, s in e.items()}
    cv_parts, oof = [], {}
    for name, e in ex.items():
        cv, o = evaluate(train, e, y)
        log_experiment(cv, name, e)
        cv_parts.append(cv)
        oof |= o
        print(f"  {name}: " + ", ".join(f"{m} {r:.3f}" for m, r in
                                         cv[cv.scheme == "neighborhood_5fold"][["model", "r2_log"]].values))
    cv = pd.concat(cv_parts, ignore_index=True)
    cv = pd.concat([cv[cv.scheme == "neighborhood_5fold"], cv[cv.scheme == "leave_one_borough_out"]])
    cv.round(4).to_csv(OUT / "cv_metrics.csv", index=False)

    explain = best_model(cv)   # lowest held-out error of any model
    best = scoring_model(specs)
    est, cols = specs[best]
    print(f"  best held-out model: {explain}; scoring model: {best}")

    # Back-tests: stations opened recently, held out of training and predicted as if new.
    bt_rows = []
    for m in [m for m in BACKTEST_MODELS if m in specs]:
        for event, ids in [("Second Avenue Subway (2017)", SAS), ("34 St-Hudson Yards (2015)", HUDSON_YARDS)]:
            b = backtest(train, *specs[m], ids)
            bt_rows.append({"model": m, "event": event, "actual": int(b.weekday_riders.sum()),
                            "predicted": int(b.predicted.sum()),
                            "error_pct": round((b.predicted.sum() / b.weekday_riders.sum() - 1) * 100)})
    backtests = pd.DataFrame(bt_rows)
    backtests.to_csv(OUT / "backtests.csv", index=False)

    oof_df = train[["station_complex_id", "station_complex", "borough", "nta2020", "hex_id", "weekday_riders"]].copy()
    for name, p in oof.items():
        oof_df[f"pred_{name}"] = np.round(np.expm1(p))
    oof_df["best_error_pct"] = np.round((oof_df[f"pred_{best}"] - oof_df.weekday_riders)
                                        / oof_df.weekday_riders * 100, 1)
    oof_df.sort_values("best_error_pct", key=abs, ascending=False).to_csv(OUT / "oof_predictions.csv", index=False)

    imp = importance(train, est, cols)
    imp.to_csv(OUT / "importance.csv", index=False)
    fail, worst = failure_analysis(train, oof[best])
    pd.concat([fail, worst.assign(by="worst")]).to_csv(OUT / "failure_analysis.csv", index=False)
    sas = backtest(train, est, cols, SAS)

    # Closures: stations open fewer than MIN_DAYS days in 2025 (the Rockaways) have odd averages.
    # (a) the best model scored on full-year stations only; (b) retrained without the others.
    full = train.full_year.to_numpy() == 1
    cv_a, _ = evaluate(train, {f"{best}_scored_full_year": (est, cols)}, y, mask=full)
    sub = train[full].reset_index(drop=True)
    cv_b, _ = evaluate(sub, {f"{best}_trained_full_year": (est, cols)})
    closures = pd.concat([cv_a, cv_b], ignore_index=True)
    log_experiment(closures, "closures", {f"{best}_scored_full_year": (est, cols),
                                          f"{best}_trained_full_year": (est, cols)},
                   note=f"{(~full).sum()} stations open < {MIN_DAYS} days")

    cand_out, _ = score_candidates(train, d.cand, est, cols)
    # Service scenario for a new station: 'local' (default) vs 'extend' the nearest line.
    scen_md = []
    if any(c in SERVICE_COLS for c in cols):
        ext = d.cand.copy()
        for c in ["net_routes", "net_peak_trains_hr", "net_daily_trains"]:
            ext[c] = ext[f"{c}__extend"]
        cand_ext, _ = score_candidates(train, ext, est, cols)
        cand_out = cand_out.merge(cand_ext[["hex_id", "predicted_riders", "new_riders", "rank"]]
                                  .add_suffix("_extend").rename(columns={"hex_id_extend": "hex_id"}), on="hex_id")
        top_l = set(cand_out.nsmallest(20, "rank").hex_id)
        top_e = set(cand_out.nsmallest(20, "rank_extend").hex_id)
        scen_md = ["## Service scenario for a new station", "",
                   f"Top 20 sites shared between the 'local' (one route, typical one-route frequency) and "
                   f"'extend' (nearest station's routes and frequency) scenarios: **{len(top_l & top_e)} of 20**. "
                   f"Median predicted riders, eligible sites: local "
                   f"{cand_out[cand_out.eligible == 1].predicted_riders.median():,.0f}, extend "
                   f"{cand_out[cand_out.eligible == 1].predicted_riders_extend.median():,.0f}.", ""]
        print(f"  scenario overlap (top 20, local vs extend): {len(top_l & top_e)}/20")
    cand_out.to_csv(OUT / "candidate_predictions.csv", index=False)

    abl_md = []
    if args.ablation:
        abl, abl_r2 = ablation(train, est, cols, d.groups)
        abl.round(4).to_csv(OUT / "ablation.csv", index=False)
        abl_md = [f"## Ablation by feature group ({best}, all features R² = {abl_r2:.3f})", "",
                  abl.round(3).set_index("group").to_markdown(), ""]

    nb = cv[cv.scheme == "neighborhood_5fold"].set_index("model").drop(columns="scheme")
    lobo = cv[cv.scheme == "leave_one_borough_out"].set_index("model").drop(columns=["scheme", "r2_log_sd"])
    top = cand_out[cand_out.eligible == 1].head(15)
    fmt = lambda df: df.round(3).to_markdown()
    lines = [
        f"# Ridership model results ({date.today().isoformat()})", "",
        f"{len(train)} subway station complexes, target log(1 + mean weekday entries, 2025). Feature sets: "
        + ", ".join(f"`{k}` ({len(v)})" for k, v in d.sets.items())
        + f". Scores are on stations the model did not train on. Every run is also logged in "
        f"`experiments.csv`.", "",
        f"**Best held-out model: {explain}** (explains existing ridership). **Scoring model for candidate "
        f"sites: {best}**: it uses where a station sits in the network (what can be reached in 30 minutes) "
        "but not its service level (routes, trains/hour, transfer). Service follows demand (the MTA runs "
        "more trains where riders are) and is unknown for a new station, so models that use it explain "
        "existing stations well but under-predict new one-line stations; see the back-tests.", "",
        f"## Whole neighborhoods held out (5 folds by NTA, mean of {REPEATS} shuffles; r2_log_sd = spread)", "",
        fmt(nb), "", "## Whole boroughs held out", "", fmt(lobo), "",
        "`r2_log`, `mae_log`, `rmse_log` are on the log scale the model trains on; `mae_riders` is in weekday "
        "entries; `median_abs_pct_err` is the typical miss in percent; `spearman` is rank agreement "
        "(what matters for ranking sites).", "",
        f"## Where {best} goes wrong (held-out predictions; bias in log units, + = over-predicted)", "",
        fmt(fail.set_index(["by", "group"])), "",
        "Worst misses:", "", fmt(worst.set_index("station_complex")), "",
        f"## Most important features ({best}, permutation on held-out neighborhoods)", "",
        fmt(imp.head(15).set_index("feature")), "",
        *abl_md,
        "## Back-tests: recent stations held out and predicted as if new", "",
        "Total weekday riders of the held-out stations; error = predicted / actual - 1.", "",
        fmt(backtests.pivot(index="model", columns="event", values="error_pct")), "",
        f"Second Avenue Subway station by station ({best}):", "",
        fmt(sas.set_index("station_complex")), "",
        f"## Closures ({(~full).sum()} stations open fewer than {MIN_DAYS} days in 2025)", "",
        fmt(closures[closures.scheme == "neighborhood_5fold"].set_index("model")
            [["r2_log", "rmse_log", "median_abs_pct_err", "spearman"]]), "",
        *scen_md,
        "## Top 15 candidate hexagons by new riders", "",
        "Eligible = not a park/airport/cemetery neighborhood, at most half unbuildable land, not Staten Island "
        "(no training stations there). New riders = predicted riders x share of the 800 m walk area not "
        "already within 800 m of the subway, LIRR, Metro-North or PATH.", "",
        fmt(top[[c for c in ["hex_id", "borough", "ntaname", "predicted_riders", "predicted_p10", "predicted_p90",
                             "uncovered_share_any_rail", "new_riders", "near_any_proposal"] if c in top]]
            .set_index("hex_id")), "",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("\nHeld-out neighborhoods:")
    print(nb[["r2_log", "r2_log_sd", "rmse_log", "median_abs_pct_err", "spearman"]].round(3).to_string())
    print("\nHeld-out boroughs:")
    print(lobo[["r2_log", "median_abs_pct_err", "spearman"]].round(3).to_string())
    print("\nBias by lines served:\n" + fail[fail.by == "lines"].to_string(index=False))
    print("\nBack-tests (error %):\n" + backtests.pivot(index="model", columns="event", values="error_pct").to_string())
    print(f"\nwrote {OUT.relative_to(DATA.parent)}/")


if __name__ == "__main__":
    main()

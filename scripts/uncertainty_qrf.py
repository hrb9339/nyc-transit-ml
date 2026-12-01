"""Ranges instead of single numbers: Quantile Regression Forest (QRF) and conformalized quantile
regression (CQR) for the scoring model, and the final cautious ranking of candidate sites.

The scoring model (avg_access_exact, see notebooks/02_ridership_model.ipynb) predicts one number per site. A QRF is
the same kind of forest, but each leaf keeps the ridership of the training stations that fell in it,
so it can read off a low and a high value (here the 5th and 95th percentiles: a 90% range). Conformal
calibration then widens or narrows the ranges until 90% of held-out stations really fall inside.

Interval methods compared (all 90%, on the log scale, same neighborhood folds, nested so that
calibration never sees the neighborhood it is checked on):

  tree_spread      5th-95th percentile of the scoring forest's individual trees (uncalibrated)
  qrf              QRF 5th-95th percentiles (uncalibrated)
  conformal_novelty  scoring model +- q x novelty (the intervals of analysis_rigor.py)
  cqr              QRF percentiles, conformalized (Romano et al. 2019)
  cqr_scoring      the scoring model's prediction with the QRF's local spread around it, conformalized:
                   keeps the point prediction of the scoring model, lets the QRF decide where the range
                   is wide or narrow

The method used for candidates: the narrowest (lowest interval score) of those whose coverage is
at least 88% overall and 85% on the most novel fifth of stations; ties go to the simpler method.

Then the final ranking of eligible candidate sites: expected new riders, cautious new riders (low
end of the 90% range x share of the walk area not near rail), need, and the one-at-a-time pick.
A site is **recommended** if it is in the top 20 both by expected and by cautious new riders and is
not out of the training range; **promising but uncertain** if it is in the top 20 by expected new
riders only.

Writes data/model/results/uncertainty_intervals.csv, final_ranking.csv, uncertainty_summary.md.
Usage:   python scripts/uncertainty_qrf.py   (after notebooks/02_ridership_model.ipynb, gap_score.py, analysis_rigor.py)
"""

from datetime import date

import numpy as np
import pandas as pd
from quantile_forest import RandomForestQuantileRegressor
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

from analysis_rigor import neighborhood_folds, novelty, novelty_space
from modeling import OUT, SEED, experiments, load_data, log_experiment, metrics, scoring_model

ALPHA = 0.10
Q = [ALPHA / 2, 0.5, 1 - ALPHA / 2]
TOP = 20
MIN_COVERAGE, MIN_COVERAGE_NOVEL = 0.88, 0.85
SIMPLICITY = ["conformal_novelty", "cqr_scoring", "cqr", "qrf", "tree_spread"]   # tie-break order


def qrf(**kw):
    params = dict(n_estimators=500, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=SEED) | kw
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestQuantileRegressor(**params))


def qrf_predict(model, X):
    """(lo, median, hi) on the log scale."""
    p = model.predict(X, quantiles=Q)
    return p[:, 0], p[:, 1], p[:, 2]


def tree_spread(model, X):
    """5th-95th percentile across the trees of the forest inside the scoring model (a VotingRegressor)."""
    forest = model.named_estimators_["rf"]
    x = forest[:-1].transform(X)
    trees = np.stack([t.predict(x) for t in forest[-1].estimators_])
    return np.percentile(trees, 100 * Q[0], axis=0), np.percentile(trees, 100 * Q[2], axis=0)


def base_preds(est, cols, train, y, tr, te, nov):
    """Everything the interval methods need, fitted on rows tr and evaluated on rows te."""
    X = train[cols]
    m = clone(est).fit(X.iloc[tr], y[tr])
    q = clone(qrf()).fit(X.iloc[tr], y[tr])
    lo, med, hi = qrf_predict(q, X.iloc[te])
    t_lo, t_hi = tree_spread(m, X.iloc[te])
    return {"p": m.predict(X.iloc[te]), "q_lo": lo, "q_med": med, "q_hi": hi, "t_lo": t_lo, "t_hi": t_hi,
            "nov": nov[te]}


def raw_bounds(b):
    """Uncalibrated bounds and the conformity score of each method: interval = [lo - s, hi + s]
    (additive) or p +- s x scale (scaled)."""
    shift = b["p"] - b["q_med"]
    return {
        "tree_spread": ("fixed", b["t_lo"], b["t_hi"]),
        "qrf": ("fixed", b["q_lo"], b["q_hi"]),
        "conformal_novelty": ("scaled", b["p"], b["nov"]),
        "cqr": ("additive", b["q_lo"], b["q_hi"]),
        "cqr_scoring": ("additive", b["q_lo"] + shift, b["q_hi"] + shift),
    }


def calibrate(kind, a, c, y):
    """q-hat from calibration rows (finite-sample corrected quantile)."""
    if kind == "fixed":
        return 0.0
    n = len(y)
    level = min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)
    score = np.abs(y - a) / c if kind == "scaled" else np.maximum(a - y, y - c)
    return np.quantile(score, level, method="higher")


def apply(kind, a, c, qhat):
    if kind == "scaled":
        return a - qhat * c, a + qhat * c
    return a - qhat, c + qhat


def interval_score(y, lo, hi):
    """Winkler interval score (lower is better): width plus a penalty for every miss."""
    return (hi - lo) + 2 / ALPHA * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def main():
    d = load_data()
    train, cand, y = d.train, d.cand, d.y
    specs = {m: s for e in experiments(d).values() for m, s in e.items()}
    name = scoring_model(specs)
    est, cols = specs[name]
    folds = neighborhood_folds(train)
    space = novelty_space(train[cols])
    same_nta = [set(np.flatnonzero(train.nta2020.to_numpy() == n)) for n in train.nta2020]
    nov = novelty(space, train[cols], train[cols], exclude=same_nta)
    print(f"scoring model {name}, {len(cols)} features; nested neighborhood CV")

    methods = list(raw_bounds({k: np.zeros(1) for k in
                               ["p", "q_lo", "q_med", "q_hi", "t_lo", "t_hi", "nov"]}))
    lo = {m: np.full(len(y), np.nan) for m in methods}
    hi = {m: np.full(len(y), np.nan) for m in methods}
    p_qrf = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(folds):
        print(f"  fold {k + 1}/5")
        inner = [(tr[a], tr[b]) for a, b in GroupKFold(5, shuffle=True, random_state=SEED + 1)
                 .split(tr, groups=train.nta2020.iloc[tr])]
        cal = {m: ([], [], [], []) for m in methods}   # calibration rows: kind, a, c, y
        for itr, ite in inner:
            for m, (kind, a, c) in raw_bounds(base_preds(est, cols, train, y, itr, ite, nov)).items():
                cal[m][0].append(kind), cal[m][1].append(a), cal[m][2].append(c), cal[m][3].append(y[ite])
        outer = base_preds(est, cols, train, y, tr, te, nov)
        p_qrf[te] = outer["q_med"]
        for m, (kind, a, c) in raw_bounds(outer).items():
            qhat = calibrate(kind, np.concatenate(cal[m][1]), np.concatenate(cal[m][2]), np.concatenate(cal[m][3]))
            lo[m][te], hi[m][te] = apply(kind, a, c, qhat)

    novel = nov >= np.percentile(nov, 80)
    rows = []
    for m in methods:
        inside = (y >= lo[m]) & (y <= hi[m])
        w = hi[m] - lo[m]
        rows.append({"method": m, "calibrated": m not in ("tree_spread", "qrf"), "coverage": inside.mean(),
                     "coverage_most_novel_20pct": inside[novel].mean(), "median_width_log": np.median(w),
                     "median_ratio_hi_lo": np.exp(np.median(w)),
                     "width_ratio_novel_vs_rest": np.median(w[novel]) / np.median(w[~novel]),
                     "interval_score": interval_score(y, lo[m], hi[m]).mean()})
    res = pd.DataFrame(rows)
    ok = res[(res.coverage >= MIN_COVERAGE) & (res.coverage_most_novel_20pct >= MIN_COVERAGE_NOVEL)].copy()
    ok["order"] = ok.method.map(SIMPLICITY.index)
    chosen = ok.sort_values(["interval_score", "order"]).method.iloc[0] if len(ok) else "conformal_novelty"
    res["chosen"] = (res.method == chosen).astype(int)
    res.round(4).to_csv(OUT / "uncertainty_intervals.csv", index=False)
    print(res.round(3).to_string(index=False))
    print("chosen:", chosen)

    # QRF as a point predictor, for the experiment log (same protocol as every other model)
    cv_q = pd.DataFrame([{"scheme": "neighborhood_5fold", "model": "qrf_access_exact",
                          **metrics(y, p_qrf), "r2_log_sd": np.nan}])
    log_experiment(cv_q, "uncertainty", {"qrf_access_exact": (None, cols)},
                   note="QRF median, one neighborhood shuffle; intervals in uncertainty_intervals.csv")

    # ---------------------------------------------------------------- candidates
    oof = {k: np.full(len(y), np.nan) for k in ["p", "q_lo", "q_med", "q_hi", "t_lo", "t_hi", "nov"]}
    for tr, te in folds:   # calibration on out-of-fold predictions of all stations
        b = base_preds(est, cols, train, y, tr, te, nov)
        for k in oof:
            oof[k][te] = b[k]
    kind, a, c = raw_bounds(oof)[chosen]
    qhat = calibrate(kind, a, c, y)
    nov_cand = novelty(space, train[cols], cand[cols])
    full = base_preds(est, cols, pd.concat([train, cand], ignore_index=True), np.r_[y, np.zeros(len(cand))],
                      np.arange(len(train)), np.arange(len(train), len(train) + len(cand)), np.r_[nov, nov_cand])
    kind, a, c = raw_bounds(full)[chosen]
    c_lo, c_hi = apply(kind, a, c, qhat)

    cp = pd.read_csv(OUT / "candidate_predictions.csv")
    gh = pd.read_csv(OUT / "gap_hexes.csv")[["hex_id", "gap_need_night", "gap_need_day", "pick"]]
    iv = pd.DataFrame({"hex_id": cand.hex_id, "riders_lo90_final": np.round(np.expm1(c_lo)),
                       "riders_hi90_final": np.round(np.expm1(c_hi)),
                       "qrf_median": np.round(np.expm1(full["q_med"]))})
    f = cp[cp.eligible == 1].merge(iv, on="hex_id", how="left").merge(gh, on="hex_id", how="left")
    unc = f.uncovered_share_any_rail.fillna(0)
    f["new_riders_cautious"] = np.round(f.riders_lo90_final * unc)
    f["rank_expected"] = f.new_riders.rank(ascending=False, method="min").astype(int)
    f["rank_cautious"] = f.new_riders_cautious.rank(ascending=False, method="min").astype(int)
    f["need_pct_day"] = (f.gap_need_day.rank(pct=True) * 100).round(0)
    f["need_pct_night"] = (f.gap_need_night.rank(pct=True) * 100).round(0)
    both = (f.rank_expected <= TOP) & (f.rank_cautious <= TOP)
    f["verdict"] = np.select([both & (f.out_of_range == 0), f.rank_expected <= TOP],
                             ["recommended", "promising but uncertain"], "")
    f = f.sort_values(["rank_cautious", "rank_expected"])
    keep = ["rank_cautious", "rank_expected", "verdict", "hex_id", "borough", "ntaname", "predicted_riders",
            "riders_lo90_final", "riders_hi90_final", "new_riders", "new_riders_cautious", "qrf_median",
            "uncovered_share_any_rail", "need_pct_night", "need_pct_day", "pick", "novelty", "out_of_range",
            "near_any_proposal"]
    f[keep].to_csv(OUT / "final_ranking.csv", index=False)

    # ---------------------------------------------------------------- summary
    fmt = lambda df: df.round(3).to_markdown(index=False)
    show = ["verdict", "rank_expected", "rank_cautious", "borough", "ntaname", "predicted_riders",
            "riders_lo90_final", "riders_hi90_final", "new_riders_cautious", "need_pct_night", "pick"]
    rec = f[f.verdict == "recommended"].sort_values("rank_cautious")
    unc_sites = f[f.verdict == "promising but uncertain"].sort_values("rank_expected")
    lbl = {"tree_spread": "tree spread", "qrf": "QRF", "conformal_novelty": "conformal x novelty",
           "cqr": "CQR (QRF, conformalized)", "cqr_scoring": "CQR around the scoring model"}
    md = [f"# Ranges instead of single numbers: QRF and conformal intervals ({date.today().isoformat()})", "",
          f"Scoring model **{name}** ({len(cols)} features). 90% ranges on the log scale, whole neighborhoods "
          "held out (5 folds), calibrated on inner held-out neighborhoods only (nested). The most novel 20% are "
          "the stations least like any training station from another neighborhood.", "",
          "## Which ranges are honest?", "", fmt(res.assign(method=res.method.map(lbl))), "",
          f"`median_ratio_hi_lo` = typical high end / low end (e.g. 6 means 2,000-12,000). `interval_score` "
          f"(lower is better) = width plus a penalty for each miss. Chosen for candidates: **{lbl[chosen]}** "
          f"(the lowest interval score with coverage >= {MIN_COVERAGE:.0%} overall and >= "
          f"{MIN_COVERAGE_NOVEL:.0%} on the most novel stations).", "",
          f"QRF median as a point prediction: R² {cv_q.r2_log.iloc[0]:.3f} (one shuffle; the scoring model is "
          "in summary.md). The QRF is used for ranges, not for the prediction itself.", "",
          f"## Recommended sites ({len(rec)})", "",
          f"In the top {TOP} both by expected new riders and by cautious new riders (low end of the range x share "
          "of the walk area not near rail), and inside the training range.", "",
          fmt(rec[show]) if len(rec) else "(none)", "",
          f"## Promising but uncertain ({len(unc_sites)})", "",
          f"Top {TOP} by expected new riders only: the model's middle estimate is high, but the low end is not, "
          "or the site is unlike any training station. Worth a closer study before committing.", "",
          fmt(unc_sites[show]) if len(unc_sites) else "(none)", "",
          "Full table: `final_ranking.csv` (every eligible candidate). `need_pct_*` = percentile of the "
          "Transit Gap Score need (gap_score.py); `pick` = order in the one-at-a-time picks.", ""]
    (OUT / "uncertainty_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"recommended {len(rec)}, promising but uncertain {len(unc_sites)}")


if __name__ == "__main__":
    main()

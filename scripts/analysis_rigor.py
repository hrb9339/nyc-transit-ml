"""How far can the scoring model be trusted for new stations? Rigor checks, each answering
one question, all with the shared protocol in scripts/modeling.py.

  1. shift        How different are candidate sites from the stations the model learned from?
                  (adversarial validation: can a classifier tell them apart?) Does held-out error
                  grow with novelty, and which candidates lie outside the training range?
  2. conformal    Are the prediction intervals honest? Split-conformal intervals calibrated on
                  held-out neighborhoods (nested, so coverage is measured on unseen ones), plain
                  and scaled by novelty.
  3. moran        Do held-out errors cluster in space (Moran's I)? If so, something spatial is
                  missing from the features.
  4. learning     Would more stations help? Held-out R² as the training set grows.
  5. pdp          What shape do the main effects have? (partial dependence)
  6. ranking      How stable are the top 20 sites when one choice changes: model, target year
                  (2019 vs 2025), definition of new riders?
  7. need         How stable is the need map (Transit Gap Score) to a, the walk thresholds and
                  walking vs straight-line distance?
  8. equity       Who lives where the model points? Income, car-free households and poverty of
                  the top sites vs all candidates.

Writes data/model/results/rigor_*.csv and rigor_summary.md; adds novelty, out-of-range flag and
90% intervals to candidate_predictions.csv.
Usage:   python scripts/analysis_rigor.py   (after model_ridership.py and gap_score.py)
"""

from datetime import date

import numpy as np
import pandas as pd
from esda.moran import Moran
from libpysal.weights import KNN
from pyproj import Transformer
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import partial_dependence
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from features_common import DATA, FEATURES
from gap_score import FAR_M, NEAR_M
from model_ridership import experiments, scoring_model
from modeling import OUT, SEED, load_data

to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True).transform
ALPHA = 0.10   # 90% intervals
K_NOVELTY = 10
TOP = 20


def neighborhood_folds(train, seed=SEED):
    return list(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(train, groups=train.nta2020))


def oof_predict(est, X, y, folds):
    p = np.full(len(y), np.nan)
    for tr, te in folds:
        p[te] = clone(est).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return p


def novelty_space(train_X):
    """log1p + standardize, fitted on training stations."""
    return make_pipeline(SimpleImputer(strategy="median"),
                         FunctionTransformer(lambda x: np.log1p(np.clip(x, 0, None))), StandardScaler()).fit(train_X)


def novelty(space, ref_X, query_X, exclude=None):
    """Mean distance to the K nearest reference stations; exclude[i] = reference rows query i may not use."""
    R, Q = space.transform(ref_X), space.transform(query_X)
    nn = NearestNeighbors(n_neighbors=min(len(R), K_NOVELTY + 60)).fit(R)
    dist, idx = nn.kneighbors(Q)
    out = np.empty(len(Q))
    for i in range(len(Q)):
        keep = [d for d, j in zip(dist[i], idx[i]) if exclude is None or j not in exclude[i]][:K_NOVELTY]
        out[i] = np.mean(keep)
    return out


def top_overlap(a, b, k=TOP):
    return len(set(a[:k]) & set(b[:k]))


def main():
    d = load_data()
    train, cand = d.train, d.cand
    y = d.y
    specs = {m: s for e in experiments(d).values() for m, s in e.items()}
    SCORING_MODEL = scoring_model(specs)
    est, cols = specs[SCORING_MODEL]
    folds = neighborhood_folds(train)
    md = [f"# How far can the scoring model be trusted? ({date.today().isoformat()})", "",
          f"Scoring model: **{SCORING_MODEL}** ({len(cols)} features). Held-out = whole neighborhoods (5 folds by "
          "NTA). Each section answers one question.", ""]
    fmt = lambda df: df.round(3).to_markdown()
    print("1. distribution shift")

    # ---------------------------------------------------------------- 1. shift
    X_all = pd.concat([train[cols], cand[cols]], ignore_index=True)
    lab = np.r_[np.zeros(len(train)), np.ones(len(cand))]
    clf = make_pipeline(SimpleImputer(strategy="median"),
                        RandomForestClassifier(n_estimators=500, min_samples_leaf=3, class_weight="balanced",
                                               n_jobs=-1, random_state=SEED))
    prob = cross_val_predict(clf, X_all, lab, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                             method="predict_proba")[:, 1]
    auc = roc_auc_score(lab, prob)
    imp = pd.Series(clf.fit(X_all, lab)[-1].feature_importances_, index=cols).sort_values(ascending=False)
    # The same test on eligible candidates only (parks, airports, cemeteries and Staten Island removed)
    elig_mask = ((cand.nonresidential_nta != 1) & (cand.share_unbuilt_unlivable <= 0.5)
                 & (cand.borough != "Staten Island")).to_numpy()
    sel = np.r_[np.ones(len(train), bool), elig_mask]
    auc_elig = roc_auc_score(lab[sel], cross_val_predict(clf, X_all[sel], lab[sel], cv=StratifiedKFold(
        5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1])

    space = novelty_space(train[cols])
    same_nta = [set(np.flatnonzero(train.nta2020.to_numpy() == n)) for n in train.nta2020]
    nov_train = novelty(space, train[cols], train[cols], exclude=same_nta)
    nov_cand = novelty(space, train[cols], cand[cols])
    p_oof = oof_predict(est, train[cols], y, folds)
    abs_err = np.abs(p_oof - y)
    q = pd.qcut(nov_train, 5, labels=[f"Q{i}" for i in range(1, 6)])
    err_by_nov = pd.DataFrame({"novelty": nov_train, "abs_error_log": abs_err, "quintile": q}) \
        .groupby("quintile", observed=True).agg(stations=("novelty", "size"), novelty_mean=("novelty", "mean"),
                                                mean_abs_error_log=("abs_error_log", "mean"))
    rho = spearmanr(nov_train, abs_err).statistic
    err_by_nov.reset_index().to_csv(OUT / "rigor_novelty_error.csv", index=False)
    pd.DataFrame({"station_complex_id": train.station_complex_id, "novelty": nov_train.round(3),
                  "abs_error_log": abs_err.round(4)}).to_csv(OUT / "rigor_shift_stations.csv", index=False)
    limit = np.percentile(nov_train, 95)
    cand_flag = nov_cand > limit
    pd.DataFrame({"hex_id": cand.hex_id, "novelty": nov_cand.round(3), "station_likeness": 1 - prob[len(train):],
                  "out_of_range": cand_flag.astype(int)}).to_csv(OUT / "rigor_shift_candidates.csv", index=False)
    md += ["## 1. Distribution shift: are candidate sites like the stations the model learned from?", "",
           f"A classifier separates stations from candidate hexagons with **AUC {auc:.3f}** (all candidates) and "
           f"**{auc_elig:.3f}** (eligible candidates only); 0.5 would mean indistinguishable. Most telling "
           "features (impurity importance):", "", fmt(imp.head(8).rename("importance").to_frame()), "",
           f"Novelty = mean distance to the {K_NOVELTY} most similar training stations from other neighborhoods "
           f"(log-standardized features). Held-out error grows with novelty (Spearman {rho:.2f}):", "",
           fmt(err_by_nov), "",
           f"Candidates beyond the 95th percentile of station novelty ({limit:.2f}) are flagged **out of range**: "
           f"{cand_flag.sum()} of {len(cand)} ({cand_flag[elig_mask].sum()} of {elig_mask.sum()} eligible).", ""]

    # ---------------------------------------------------------------- 2. conformal
    print("2. conformal intervals")
    rows = []
    for name, scale_fn in [("plain", lambda n: np.ones_like(n)), ("novelty-scaled", lambda n: n)]:
        covered, widths = np.zeros(len(y), bool), np.zeros(len(y))
        for tr, te in folds:   # nested: calibrate on inner held-out residuals of the training part only
            inner = list(GroupKFold(5, shuffle=True, random_state=SEED + 1).split(tr, groups=train.nta2020.iloc[tr]))
            inner = [(tr[a], tr[b]) for a, b in inner]
            p_in = oof_predict(est, train[cols], y, inner)[tr]
            s_in = scale_fn(nov_train[tr])
            qhat = np.quantile(np.abs(y[tr] - p_in) / s_in, 1 - ALPHA)
            p_te = clone(est).fit(train.iloc[tr][cols], y[tr]).predict(train.iloc[te][cols])
            half = qhat * scale_fn(nov_train[te])
            covered[te] = np.abs(y[te] - p_te) <= half
            widths[te] = 2 * half
        rows.append({"interval": name, "target_coverage": 1 - ALPHA, "coverage": covered.mean(),
                     "coverage_most_novel_20pct": covered[nov_train >= np.percentile(nov_train, 80)].mean(),
                     "median_width_log": np.median(widths),
                     "median_ratio_hi_lo": np.exp(np.median(widths))})
    conf = pd.DataFrame(rows)
    conf.to_csv(OUT / "rigor_conformal.csv", index=False)
    # final intervals for candidates: novelty-scaled, calibrated on all held-out residuals
    q_final = np.quantile(abs_err / nov_train, 1 - ALPHA)
    cp = pd.read_csv(OUT / "candidate_predictions.csv")
    cp = cp.drop(columns=[c for c in ["novelty", "out_of_range", "riders_lo90", "riders_hi90"] if c in cp])
    extra = pd.DataFrame({"hex_id": cand.hex_id, "novelty": nov_cand.round(3), "out_of_range": cand_flag.astype(int)})
    cp = cp.merge(extra, on="hex_id", how="left")
    lp = np.log1p(cp.predicted_riders)
    cp["riders_lo90"] = np.round(np.expm1(lp - q_final * cp.novelty))
    cp["riders_hi90"] = np.round(np.expm1(lp + q_final * cp.novelty))
    cp.to_csv(OUT / "candidate_predictions.csv", index=False)
    md += ["## 2. Are the prediction intervals honest? (split-conformal, 90%)", "",
           "Calibrated on held-out residuals of the training neighborhoods only, then checked on the held-out "
           "neighborhood (nested), so coverage is measured on stations the calibration never saw.", "",
           fmt(conf.set_index("interval")), "",
           "Novelty-scaled intervals are wider where the model is extrapolating; candidate intervals "
           "(`riders_lo90`, `riders_hi90` in candidate_predictions.csv) use them.", ""]

    # ---------------------------------------------------------------- 3. Moran's I
    print("3. spatial autocorrelation")
    sc = pd.read_csv(DATA / "ridership" / "station_complexes.csv", comment="#", dtype={"station_complex_id": str})
    xy = train[["station_complex_id"]].merge(sc[["station_complex_id", "longitude", "latitude"]], how="left")
    ux, uy = to_utm(xy.longitude.values, xy.latitude.values)
    w = KNN.from_array(np.column_stack([ux, uy]), k=8)
    w.transform = "r"
    moran_rows = []
    for name in [SCORING_MODEL, "drm", "rf", "mean"]:
        if name not in specs:
            continue
        e, c = specs[name]
        res = y - (p_oof if name == SCORING_MODEL else oof_predict(e, train[c], y, folds))
        m = Moran(res, w, permutations=999)
        moran_rows.append({"model": name, "morans_I": m.I, "p_value": m.p_sim})
    moran = pd.DataFrame(moran_rows)
    moran.to_csv(OUT / "rigor_moran.csv", index=False)
    md += ["## 3. Do held-out errors cluster in space? (Moran's I, 8 nearest stations)", "",
           fmt(moran.set_index("model")), "",
           "I near 0 = errors are spatially random; positive and significant = neighbouring stations are "
           "mis-predicted together, i.e. something spatial is missing from the features.", ""]

    # ---------------------------------------------------------------- 4. learning curve
    print("4. learning curve")
    lc = []
    rng = np.random.default_rng(SEED)
    for frac in [0.25, 0.5, 0.75, 1.0]:
        for rep in range(3):
            p = np.full(len(y), np.nan)
            for tr, te in folds:
                ntas = train.nta2020.iloc[tr].unique()
                keep = rng.choice(ntas, max(2, int(round(frac * len(ntas)))), replace=False)
                sub = tr[train.nta2020.iloc[tr].isin(keep).to_numpy()]
                p[te] = clone(est).fit(train.iloc[sub][cols], y[sub]).predict(train.iloc[te][cols])
            lc.append({"train_fraction": frac, "train_stations": int(round(frac * len(y) * 0.8)),
                       "rep": rep, "r2_log": r2_score(y, p)})
    lc = pd.DataFrame(lc).groupby(["train_fraction", "train_stations"]).r2_log.agg(["mean", "std"]).reset_index()
    lc.to_csv(OUT / "rigor_learning_curve.csv", index=False)
    md += ["## 4. Would more stations help? (held-out R² vs training size, whole neighborhoods subsampled)", "",
           fmt(lc.set_index("train_fraction")), ""]

    # ---------------------------------------------------------------- 5. partial dependence
    print("5. partial dependence")
    imp_path = OUT / "importance.csv"
    top_feats = pd.read_csv(imp_path).feature.head(6).tolist() if imp_path.exists() else cols[:6]
    top_feats = [f for f in top_feats if f in cols]
    final = clone(est).fit(train[cols], y)
    pdp_rows = []
    for f in top_feats:
        r = partial_dependence(final, train[cols], [f], grid_resolution=20, percentiles=(0.05, 0.95))
        for v, a in zip(r["grid_values"][0], r["average"][0]):
            pdp_rows.append({"feature": f, "value": v, "pred_log": a, "pred_riders": np.expm1(a)})
    pd.DataFrame(pdp_rows).to_csv(OUT / "rigor_partial_dependence.csv", index=False)
    md += [f"## 5. Partial dependence: rigor_partial_dependence.csv ({', '.join(top_feats)})", ""]

    # ---------------------------------------------------------------- 6. ranking robustness
    print("6. ranking robustness")
    base = cp[cp.eligible == 1].sort_values("new_riders", ascending=False)
    base_ids = base.hex_id.tolist()

    def ranking(e, c, target=None, use_uncovered=True, rows=None):
        tr = train if rows is None else train[rows]
        yy = (tr.log_weekday_riders if target is None else np.log1p(tr[target])).to_numpy()
        m = clone(e).fit(tr[c], yy)
        out = cand[["hex_id"]].copy()
        p = np.expm1(m.predict(cand[c]))
        out["v"] = p * (cand.uncovered_share_any_rail.fillna(0) if use_uncovered else 1)
        out = out[out.hex_id.isin(base_ids)].sort_values("v", ascending=False)
        return out.hex_id.tolist(), out.set_index("hex_id").v

    variants = {}
    for m in ["rf_access", "linear_access", "drm_access", "rf", "linear_walk", "drm"]:
        if m in specs:
            variants[f"model: {m}"] = ranking(*specs[m])
    has19 = train.weekday_riders_2019.notna().to_numpy()
    variants["target: 2019 ridership (pre-COVID)"] = ranking(est, cols, "weekday_riders_2019", rows=has19)
    variants["new riders = predicted only (ignore existing coverage)"] = ranking(est, cols, use_uncovered=False)
    sub_unc = cand.set_index("hex_id").uncovered_share_subway.fillna(0)
    alt = (base.set_index("hex_id").predicted_riders * sub_unc.reindex(base.hex_id)).sort_values(ascending=False)
    variants["coverage: subway only (ignore LIRR/MNR/PATH)"] = (alt.index.tolist(), alt)
    # Cautious ranking: the low end of the 90% interval, which penalizes sites the model knows little about.
    lo = base.set_index("hex_id")
    lo = (lo.riders_lo90 * lo.uncovered_share_any_rail.fillna(0)).sort_values(ascending=False)
    variants["cautious: 90% lower bound x coverage"] = (lo.index.tolist(), lo)
    base_v = base.set_index("hex_id").new_riders
    rob = pd.DataFrame([{"variant": k, f"top{TOP}_shared": top_overlap(base_ids, ids),
                         "spearman_all_eligible": spearmanr(base_v, v.reindex(base_v.index)).statistic}
                        for k, (ids, v) in variants.items()])
    rob.to_csv(OUT / "rigor_ranking_robustness.csv", index=False)
    md += [f"## 6. How stable are the top {TOP} sites? (shared with the scoring model's top {TOP})", "",
           fmt(rob.set_index("variant")), ""]

    # ---------------------------------------------------------------- 7. need robustness
    print("7. need robustness")
    gh = pd.read_csv(OUT / "gap_hexes.csv")
    hexf = pd.read_csv(FEATURES / "hex_features.csv", comment="#")[["hex_id", "nearest_station_m"]]
    gh = gh.merge(hexf, on="hex_id")
    land = gh.land_km2.where(gh.land_km2 > 0.05)

    def need(a=0.5, near=NEAR_M, far=FAR_M, dist="walk_to_entrance_m", window="day"):
        f = np.clip((gh[dist] - near) / (far - near), 0, 1)
        pop = gh.population if window == "night" else gh.jobs + gh.students + a * gh.population
        return (pop * f / land).fillna(0)

    def top_hex(s):
        return s.sort_values(ascending=False).index[:TOP].tolist()

    nrows = []
    for window in ["night", "day"]:
        b = need(window=window)
        b_top = gh.hex_id.iloc[top_hex(b)].tolist()
        tests = {"walk 800 m cutoff (0/1)": dict(near=799, far=800), "walk 400-800 m": dict(near=400, far=800),
                 "walk 800-1600 m": dict(near=800, far=1600),
                 "straight-line distance": dict(dist="nearest_station_m")}
        if window == "day":
            tests |= {"a = 0.25": dict(a=0.25), "a = 0.75": dict(a=0.75)}
        for name, kw in tests.items():
            v = need(window=window, **kw)
            nrows.append({"window": window, "variant": name,
                          f"top{TOP}_shared": top_overlap(b_top, gh.hex_id.iloc[top_hex(v)].tolist()),
                          "spearman": spearmanr(b, v).statistic})
    needrob = pd.DataFrame(nrows)
    needrob.to_csv(OUT / "rigor_need_robustness.csv", index=False)
    md += [f"## 7. How stable is the need map? (top {TOP} hexagons shared with the default: walk, 400-1,200 m, "
           "a = 0.5)", "", fmt(needrob.set_index(["window", "variant"])), ""]

    # ---------------------------------------------------------------- 8. equity
    print("8. equity")
    eq_cols = ["median_hh_income", "share_no_vehicle", "share_below_poverty"]
    pop = cand.set_index("hex_id").population
    def wavg(ids, c):
        v = cand.set_index("hex_id").loc[ids, c]
        wts = pop.loc[ids].fillna(0)
        ok = v.notna() & (wts > 0)
        return np.average(v[ok], weights=wts[ok])
    picks = pd.read_csv(OUT / "gap_picks.csv").hex_id.tolist()
    groups = {f"top {TOP} by new riders": base_ids[:TOP], "stations picked one at a time": picks,
              f"top {TOP} by night need": gh[gh.eligible == 1].nlargest(TOP, "gap_need_night").hex_id.tolist(),
              "all eligible candidates": base_ids}
    eq = pd.DataFrame([{"group": g, **{c: wavg(ids, c) for c in eq_cols}} for g, ids in groups.items()])
    city = train[eq_cols].median()
    eq.to_csv(OUT / "rigor_equity.csv", index=False)
    md += ["## 8. Who lives where the model points? (population-weighted, ACS)", "", fmt(eq.set_index("group")), "",
           "Ridership-maximizing sites and high-need sites need not be the same places; comparing the rows shows "
           "whether optimizing riders favours better-off or car-free neighbourhoods. "
           f"(Median over station hexagons: income {city.median_hh_income:,.0f}, no-vehicle share "
           f"{city.share_no_vehicle:.2f}.)", ""]

    (OUT / "rigor_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"AUC {auc:.3f} (eligible {auc_elig:.3f}); novelty-error rho {rho:.2f}; out of range {cand_flag.sum()}")
    print(conf.round(3).to_string(index=False))
    print(moran.round(3).to_string(index=False))
    print(lc.round(3).to_string(index=False))
    print(rob.round(3).to_string(index=False))
    print(needrob.round(3).to_string(index=False))
    print(eq.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

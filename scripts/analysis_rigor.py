"""How unlike the training stations are the candidate sites? Novelty, the out-of-range flag and
90% ranges for every candidate site.

A candidate site can be unlike every station the model learned from. This script tests how
different candidates are as a group (adversarial validation: can a classifier tell them apart from
stations? AUC 0.5 = no, 1 = perfectly), measures how unlike each site is (novelty), flags the sites
beyond the training range, and gives each site a 90% range of predicted riders that is wider where
the model is extrapolating:

  novelty       mean distance to the 10 most similar training stations from other neighborhoods
                (log-standardized features)
  out_of_range  1 if a site's novelty is beyond the 95th percentile of the training stations'
  riders_lo90,  split-conformal 90% range of predicted riders, scaled by novelty and calibrated on
  riders_hi90   held-out residuals (whole neighborhoods held out)

It adds these columns to data/model/results/candidate_predictions.csv and writes the
distribution-shift results (AUC, error vs novelty, out-of-range counts) to rigor_summary.md, with
three diagnostics: Moran's I on held-out residuals (rigor_moran.csv), the learning curve
(rigor_learning_curve.csv) and who lives at the top sites vs the high-need ones (rigor_equity.csv).
scripts/uncertainty_qrf.py uses novelty and out_of_range (only sites inside the training range can
be recommended) and imports neighborhood_folds, novelty_space and novelty from here.

Usage:   python scripts/analysis_rigor.py   (after notebooks/02_ridership_model.ipynb)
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
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from features_common import DATA
from modeling import OUT, SEED, experiments, load_data, scoring_model

to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True).transform
ALPHA = 0.10   # 90% intervals
K_NOVELTY = 10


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


def main():
    d = load_data()
    train, cand = d.train, d.cand
    y = d.y
    specs = {m: s for e in experiments(d).values() for m, s in e.items()}
    model_name = scoring_model(specs)
    est, cols = specs[model_name]
    folds = neighborhood_folds(train)

    # Adversarial validation: can a classifier tell stations from candidate sites?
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

    # Novelty of every station (against stations from other neighborhoods) and every candidate.
    space = novelty_space(train[cols])
    same_nta = [set(np.flatnonzero(train.nta2020.to_numpy() == n)) for n in train.nta2020]
    nov_train = novelty(space, train[cols], train[cols], exclude=same_nta)
    nov_cand = novelty(space, train[cols], cand[cols])
    limit = np.percentile(nov_train, 95)
    cand_flag = nov_cand > limit

    # 90% ranges: held-out errors divided by novelty, 90th percentile, then +- that x novelty.
    p_oof = oof_predict(est, train[cols], y, folds)
    abs_err = np.abs(p_oof - y)
    q_final = np.quantile(abs_err / nov_train, 1 - ALPHA)

    cp = pd.read_csv(OUT / "candidate_predictions.csv")
    cp = cp.drop(columns=[c for c in ["novelty", "out_of_range", "riders_lo90", "riders_hi90"] if c in cp])
    extra = pd.DataFrame({"hex_id": cand.hex_id, "novelty": nov_cand.round(3), "out_of_range": cand_flag.astype(int)})
    cp = cp.merge(extra, on="hex_id", how="left")
    lp = np.log1p(cp.predicted_riders)
    cp["riders_lo90"] = np.round(np.expm1(lp - q_final * cp.novelty))
    cp["riders_hi90"] = np.round(np.expm1(lp + q_final * cp.novelty))
    cp.to_csv(OUT / "candidate_predictions.csv", index=False)

    # Does held-out error grow with novelty?
    q = pd.qcut(nov_train, 5, labels=[f"Q{i}" for i in range(1, 6)])
    err_by_nov = pd.DataFrame({"novelty": nov_train, "abs_error_log": abs_err, "quintile": q}) \
        .groupby("quintile", observed=True).agg(stations=("novelty", "size"), novelty_mean=("novelty", "mean"),
                                                mean_abs_error_log=("abs_error_log", "mean"))
    rho = spearmanr(nov_train, abs_err).statistic
    fmt = lambda df: df.round(3).to_markdown()
    md = [f"# How unlike the training stations are the candidate sites? ({date.today().isoformat()})", "",
          f"Scoring model: **{model_name}** ({len(cols)} features).", "",
          f"A classifier separates stations from candidate hexagons with **AUC {auc:.3f}** (all candidates) and "
          f"**{auc_elig:.3f}** (eligible candidates only); 0.5 would mean indistinguishable. Most telling "
          "features (impurity importance):", "", fmt(imp.head(8).rename("importance").to_frame()), "",
          f"Novelty = mean distance to the {K_NOVELTY} most similar training stations from other neighborhoods "
          f"(log-standardized features). Held-out error grows with novelty (Spearman {rho:.2f}):", "",
          fmt(err_by_nov), "",
          f"Candidates beyond the 95th percentile of station novelty ({limit:.2f}) are flagged **out of range**: "
          f"{cand_flag.sum()} of {len(cand)} ({cand_flag[elig_mask].sum()} of {elig_mask.sum()} eligible). "
          "Their novelty, the flag and novelty-scaled 90% ranges are added to candidate_predictions.csv.", ""]

    # Do held-out errors cluster in space? (Moran's I on residuals, 8 nearest stations)
    print("spatial autocorrelation")
    sc = pd.read_csv(DATA / "ridership" / "station_complexes.csv", dtype={"station_complex_id": str})
    xy = train[["station_complex_id"]].merge(sc[["station_complex_id", "longitude", "latitude"]], how="left")
    ux, uy = to_utm(xy.longitude.values, xy.latitude.values)
    w = KNN.from_array(np.column_stack([ux, uy]), k=8)
    w.transform = "r"
    moran_rows = []
    for name in [model_name, "drm", "rf", "mean"]:
        if name not in specs:
            continue
        e, c = specs[name]
        res = y - (p_oof if name == model_name else oof_predict(e, train[c], y, folds))
        m = Moran(res, w, permutations=999)
        moran_rows.append({"model": name, "morans_I": m.I, "p_value": m.p_sim})
    moran = pd.DataFrame(moran_rows)
    moran.to_csv(OUT / "rigor_moran.csv", index=False)
    md += ["## Do held-out errors cluster in space? (Moran's I, 8 nearest stations)", "",
           fmt(moran.set_index("model")), "",
           "I near 0 = errors are spatially random; positive and significant = neighbouring stations are "
           "mis-predicted together, i.e. something spatial is missing from the features.", ""]

    # Would more stations help? (held-out R² as whole neighborhoods are subsampled from training)
    print("learning curve")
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
    md += ["## Would more stations help? (held-out R² vs training size, whole neighborhoods subsampled)", "",
           fmt(lc.set_index("train_fraction")), ""]

    # Who lives where the model points? (population-weighted ACS, top sites vs high-need vs all)
    print("equity")
    base_ids = cp[cp.eligible == 1].sort_values("new_riders", ascending=False).hex_id.tolist()
    gh = pd.read_csv(OUT / "gap_hexes.csv")
    eq_cols = ["median_hh_income", "share_no_vehicle", "share_below_poverty"]
    pop = cand.set_index("hex_id").population

    def wavg(ids, c):
        v = cand.set_index("hex_id").loc[ids, c]
        wts = pop.loc[ids].fillna(0)
        ok = v.notna() & (wts > 0)
        return np.average(v[ok], weights=wts[ok])

    picks = pd.read_csv(OUT / "gap_picks.csv").hex_id.tolist()
    groups = {"top 20 by new riders": base_ids[:20], "stations picked one at a time": picks,
              "top 20 by night need": gh[gh.eligible == 1].nlargest(20, "gap_need_night").hex_id.tolist(),
              "all eligible candidates": base_ids}
    eq = pd.DataFrame([{"group": g, **{c: wavg(ids, c) for c in eq_cols}} for g, ids in groups.items()])
    city = train[eq_cols].median()
    eq.to_csv(OUT / "rigor_equity.csv", index=False)
    md += ["## Who lives where the model points? (population-weighted, ACS)", "", fmt(eq.set_index("group")), "",
           "Ridership-maximizing sites and high-need sites need not be the same places; comparing the rows shows "
           "whether optimizing riders favours better-off or car-free neighbourhoods. "
           f"(Median over station hexagons: income {city.median_hh_income:,.0f}, no-vehicle share "
           f"{city.share_no_vehicle:.2f}.)", ""]

    (OUT / "rigor_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"AUC {auc:.3f} (eligible {auc_elig:.3f}); novelty-error rho {rho:.2f}; "
          f"out of range {cand_flag.sum()} of {len(cand)}; wrote candidate_predictions.csv, rigor_summary.md, "
          "rigor_moran.csv, rigor_learning_curve.csv, rigor_equity.csv")
    print(moran.round(3).to_string(index=False))
    print(lc.round(3).to_string(index=False))
    print(eq.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

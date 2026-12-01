"""Shared modelling code for the station-ridership model: one source of truth for the
data, the evaluation protocol, the model builders and the analyses, so every script
and notebook scores models the same way.

    from modeling import load_data, splits, evaluate, rf, log_linear, ...

Protocol (fixed for every experiment):
  - target: log(1 + mean weekday entries per station complex, 2025) unless stated
  - neighborhood holdout: GroupKFold(5) by 2020 NTA, repeated over REPEATS shuffles and
    averaged (one split moves R² by ~0.02); r2_log_sd is the spread over shuffles
  - borough holdout: leave one borough out (the harder "new area" test)
  - linear models log-transform features before standardizing (counts have long tails)
  - anything tuned is tuned inside the training folds, never on the folds it is scored on
  - every run is appended to data/model/results/experiments.csv (date, git commit,
    experiment, features, metrics), the record of what changed at each step
"""

import subprocess
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from features_common import FEATURES, MODEL_DIR, ROOT

MODEL = MODEL_DIR
OUT = MODEL / "results"
SEED = 0
REPEATS = 3
STUDENT_COLS = ["students", "students_k12_public", "students_k12_private", "students_college",
                "student_density", "k12_schools", "college_campuses"]
STATION_COLS = ["other_stations_1km", "nearest_other_station_m"]   # competition: defined for stations and candidates
SAS = {"477": "72 St (Q)", "476": "86 St (Q)", "475": "96 St (Q)"}   # Second Avenue Subway, opened 2017-01-01
MIN_DAYS = 300   # stations open fewer days in 2025 (Rockaway closures) are flagged


# ---------------------------------------------------------------- data

@dataclass
class Data:
    train: pd.DataFrame            # one row per subway station complex
    cand: pd.DataFrame             # one row per candidate hexagon
    sets: dict = field(default_factory=dict)   # feature-set name -> column list
    groups: dict = field(default_factory=dict) # feature group name -> column list (for ablation)

    @property
    def y(self):
        return self.train.log_weekday_riders.to_numpy()


def _read(path, **kw):
    return pd.read_csv(path, **kw)


def load_data():
    """Training stations and candidate hexagons with every feature set joined:
    hexagon features (training table), students (by hex_id), 800 m walk-area features
    and network features (by station / hexagon) when their files exist."""
    cols = pd.read_csv(MODEL / "feature_columns.csv")
    hex_feats = cols[cols.role == "feature"].column.tolist()
    train = _read(MODEL / "training.csv", dtype={"station_complex_id": str})
    cand = _read(MODEL / "candidates.csv")
    stud = _read(FEATURES / "students.csv")
    # The main grid's training table predates the student counts, so they are joined here; a table
    # rebuilt later (other grid sizes) already has them, so only missing columns are added.
    add = ["hex_id", *[c for c in stud.columns if c != "hex_id" and c not in train.columns]]
    if len(add) > 1:
        train = train.merge(stud[add], on="hex_id", how="left", validate="many_to_one")
    add = ["hex_id", *[c for c in stud.columns if c != "hex_id" and c not in cand.columns]]
    if len(add) > 1:
        cand = cand.merge(stud[add], on="hex_id", how="left", validate="one_to_one")

    ws_feats, net_feats, ex_feats = [], [], []
    if (MODEL / "catchment_stations.csv").exists():
        ws_s = _read(MODEL / "catchment_stations.csv", dtype={"station_complex_id": str})
        ws_c = _read(MODEL / "catchment_candidates.csv")
        ws_feats = [c for c in ws_s.columns if c.startswith("ws_") and c != "ws_snap_m"]
        train = train.merge(ws_s, on="station_complex_id", how="left", validate="one_to_one")
        cand = cand.merge(ws_c, on="hex_id", how="left", validate="one_to_one")
    if (MODEL / "network_stations.csv").exists():
        net_s = _read(MODEL / "network_stations.csv", dtype={"station_complex_id": str})
        net_c = _read(MODEL / "network_candidates.csv")
        net_feats = [c for c in net_s.columns if c.startswith("net_")]
        train = train.merge(net_s[["station_complex_id", *net_feats]], on="station_complex_id", how="left",
                            validate="one_to_one")
        cand = cand.merge(net_c, on="hex_id", how="left", validate="one_to_one")
    if (MODEL / "catchment_exact_stations.csv").exists():
        ex_s = _read(MODEL / "catchment_exact_stations.csv", dtype={"station_complex_id": str})
        ex_c = _read(MODEL / "catchment_exact_candidates.csv")
        ex_feats = [c for c in ex_s.columns if c.startswith("ex_")]
        train = train.merge(ex_s, on="station_complex_id", how="left", validate="one_to_one")
        cand = cand.merge(ex_c, on="hex_id", how="left", validate="one_to_one")

    numeric = set(hex_feats) | set(STUDENT_COLS) | set(ws_feats) | set(net_feats) | set(ex_feats)
    for c in train.columns:   # 0/1 dummies are read as int: keep every feature float
        if c in numeric:
            train[c] = train[c].astype(float)
    train = train.copy()   # defragment after the merges
    train["full_year"] = (train.days_with_data >= MIN_DAYS).astype(int)

    hexf = hex_feats + [c for c in STUDENT_COLS if c not in hex_feats]   # rebuilt grids already list them
    boro = [f for f in hex_feats if f.startswith("boro_")]
    sets = {"hex": hexf, "hex_no_students": [c for c in hex_feats if c not in STUDENT_COLS]}
    if ws_feats:
        sets |= {"walk": ws_feats + STATION_COLS + boro, "hex+walk": hexf + ws_feats}
    if net_feats:
        sets |= {"hex+net": hexf + net_feats}
        if ws_feats:
            sets |= {"walk+net": ws_feats + STATION_COLS + boro + net_feats}
    if ex_feats and ws_feats:
        # the walk set with its smoothed counts swapped for exact ones (rates and shares stay area-weighted)
        walk_rates = [c for c in ws_feats if c not in WS_COUNTS]
        sets |= {"walk_exact": walk_rates + ex_feats + STATION_COLS + boro}
        if net_feats:
            sets |= {"hex+access+exact": hexf + ACCESS_COLS + ex_feats}
    return Data(train, cand, sets, feature_groups(hex_feats, ws_feats, net_feats))


# walk-area columns that are counts or densities carried over from hexagons; features_catchment_exact.py
# counts these directly (ex_*), so the exact walk set drops them
WS_COUNTS = {"ws_population", "ws_jobs", "ws_floor_area_m2", "ws_res_floor_m2", "ws_com_floor_m2",
             "ws_office_floor_m2", "ws_retail_floor_m2", "ws_industrial_floor_m2", "ws_res_units", "ws_buildings",
             "ws_lot_area_km2", "ws_pop_density", "ws_job_density", "ws_res_units_per_km2", "ws_acs_population"}
ACCESS_COLS = ["net_reach_30min", "net_jobs_30min"]   # network access without service level


def feature_groups(hex_feats, ws_feats=(), net_feats=()):
    """Feature columns grouped by the source table they come from (for ablation)."""
    tables = {
        "people & jobs (Census, LODES)": "demographics", "income, cars, commuting (ACS)": "acs",
        "land use & buildings (PLUTO)": "landuse", "destinations": "destinations",
        "night-light trend (VIIRS)": "ntl_trend", "bus service": "bus", "other rail": "rail",
        "street network": "walk", "distance to Midtown/downtown": "midtown", "neighborhood type": "neighborhoods",
    }
    groups = {}
    for name, table in tables.items():
        if not (FEATURES / f"{table}.csv").exists():   # e.g. no night-light trend on other grid sizes
            continue
        header = pd.read_csv(FEATURES / f"{table}.csv", nrows=0).columns
        groups[name] = [c for c in header if c in hex_feats]
    groups["night light 2025"] = [c for c in ["ntl_mean", "ntl_sum", "ntl_density", "lit_pixels", "bright_pixels"]
                                  if c in hex_feats]
    groups["nearby stations (competition)"] = STATION_COLS
    groups["borough & area"] = [c for c in hex_feats if c.startswith("boro_")] + ["land_km2"]
    groups["students"] = STUDENT_COLS
    if ws_feats:
        groups["800 m walk area"] = list(ws_feats)
    if net_feats:
        groups["subway network"] = list(net_feats)
    return {k: v for k, v in groups.items() if v}


# ---------------------------------------------------------------- models

def mean_model():
    return DummyRegressor()


def people(cols):
    """1-feature direct-demand baseline: log(sum of the given people columns)."""
    return make_pipeline(ColumnTransformer([("p", make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(lambda x: np.log1p(x.sum(axis=1, keepdims=True)))), list(cols))]), LinearRegression())


def log_linear_on(cols):
    """Ridge on log(1 + x) of selected columns only (direct ridership model form)."""
    return make_pipeline(ColumnTransformer([("x", make_pipeline(
        SimpleImputer(strategy="median"), FunctionTransformer(lambda x: np.log1p(np.clip(x, 0, None))),
        StandardScaler()), list(cols))]), RidgeCV(alphas=np.logspace(-3, 3, 25)))


def log_linear():
    """Ridge on every feature, log-transformed then standardized (features are counts, shares, distances)."""
    return make_pipeline(SimpleImputer(strategy="median"),
                         FunctionTransformer(lambda x: np.log1p(np.clip(x, 0, None))),
                         StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))


def rf(**kw):
    params = dict(n_estimators=500, min_samples_leaf=2, max_features=0.33, n_jobs=-1, random_state=SEED) | kw
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(**params))


def average(**members):
    """Equal-weight average of the members' (log) predictions, e.g. average(rf=rf(), linear=log_linear())."""
    return VotingRegressor(list(members.items()))


def gbm(**kw):
    params = dict(random_state=SEED, learning_rate=0.05, max_iter=500, max_leaf_nodes=15, l2_regularization=1.0,
                  early_stopping=True, validation_fraction=0.15, n_iter_no_change=20) | kw
    return HistGradientBoostingRegressor(**params)


# ---------------------------------------------------------------- the 27 models

# Every model as name: (model type, feature columns), in rounds that each add one idea, and the
# model used to score new sites. notebooks/02_ridership_model.ipynb trains and compares them.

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


# ---------------------------------------------------------------- evaluation

def metrics(y_log, p_log):
    y, p = np.expm1(y_log), np.expm1(p_log)
    return {
        "r2_log": r2_score(y_log, p_log),
        "mae_log": mean_absolute_error(y_log, p_log),
        "rmse_log": np.sqrt(mean_squared_error(y_log, p_log)),
        "mae_riders": mean_absolute_error(y, p),
        "rmse_riders": np.sqrt(mean_squared_error(y, p)),
        "median_abs_pct_err": np.median(np.abs(p - y) / y) * 100,
        "spearman": spearmanr(y, p).statistic,
    }


def splits(train, repeats=REPEATS, borough=True):
    """The fixed protocol: {name: (splitter, groups)}."""
    s = {f"neighborhood_5fold_s{i}": (GroupKFold(n_splits=5, shuffle=True, random_state=i), train.nta2020)
         for i in range(repeats)}
    if borough:
        s["leave_one_borough_out"] = (LeaveOneGroupOut(), train.borough)
    return s


def cross_validate(train, specs, y, splitter, groups):
    """Out-of-fold log predictions for every (estimator, columns) in specs."""
    oof = {name: np.full(len(train), np.nan) for name in specs}
    for tr, te in splitter.split(train, y, groups):
        for name, (est, cols) in specs.items():
            m = clone(est).fit(train.iloc[tr][cols], y[tr])
            oof[name][te] = m.predict(train.iloc[te][cols])
    return oof


def evaluate(train, specs, y=None, schemes=None, mask=None):
    """Score every spec under the protocol.

    Returns (cv, oof): cv = one row per scheme and model (neighborhood rows averaged over
    shuffles, with r2_log_sd); oof = out-of-fold log predictions from the first shuffle.
    mask: optional boolean array; metrics are computed on those rows only (e.g. full-year
    stations) while training still uses every row.
    """
    y = train.log_weekday_riders.to_numpy() if y is None else y
    schemes = schemes or splits(train)
    rows, oof_first = [], None
    for scheme, (splitter, groups) in schemes.items():
        oof = cross_validate(train, specs, y, splitter, groups)
        oof_first = oof_first or oof
        for name, p in oof.items():
            keep = np.ones(len(y), bool) if mask is None else mask
            rows.append({"scheme": scheme, "model": name, **metrics(y[keep], p[keep])})
    runs = pd.DataFrame(rows)
    runs["scheme"] = runs.scheme.str.replace(r"_s\d+$", "", regex=True)
    cv = runs.groupby(["scheme", "model"], sort=False).mean().reset_index()
    cv["r2_log_sd"] = runs.groupby(["scheme", "model"], sort=False).r2_log.std().values
    return cv, oof_first


def best_model(cv, prefix=""):
    nb = cv[(cv.scheme == "neighborhood_5fold") & cv.model.str.startswith(prefix)]
    return nb.sort_values("rmse_log").model.iloc[0]


def _commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(["git", "status", "--porcelain", "scripts"], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except OSError:
        return ""


def log_experiment(cv, experiment, specs, note="", target="log_weekday_riders"):
    """Append the rows of cv to data/model/results/experiments.csv (replacing earlier rows of the
    same experiment and model, so re-running an experiment updates it instead of duplicating)."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "experiments.csv"
    rows = cv.copy()
    rows.insert(0, "experiment", experiment)
    rows.insert(0, "commit", _commit())
    rows.insert(0, "date", date.today().isoformat())
    rows["n_features"] = rows.model.map(lambda m: len(specs[m][1]) if m in specs else np.nan)
    rows["target"] = target
    rows["note"] = note
    if path.exists():
        old = pd.read_csv(path)
        key = set(zip(rows.experiment, rows.model))
        old = old[[k not in key for k in zip(old.experiment, old.model)]]
        rows = pd.concat([old, rows], ignore_index=True)
    rows.round(4).to_csv(path, index=False)


# ---------------------------------------------------------------- analyses

def importance(train, est, cols, y=None, repeats=5):
    """Permutation importance on held-out neighborhoods (first shuffle), as increase in RMSE (log)."""
    y = train.log_weekday_riders.to_numpy() if y is None else y
    splitter, groups = splits(train, repeats=1, borough=False)["neighborhood_5fold_s0"]
    imp = np.zeros(len(cols))
    for tr, te in splitter.split(train, y, groups):
        m = clone(est).fit(train.iloc[tr][cols], y[tr])
        r = permutation_importance(m, train.iloc[te][cols], y[te], n_repeats=repeats, random_state=SEED,
                                   scoring="neg_root_mean_squared_error", n_jobs=-1)
        imp += r.importances_mean / splitter.n_splits
    return pd.DataFrame({"feature": cols, "rmse_increase_log": np.round(imp, 5)}) \
        .sort_values("rmse_increase_log", ascending=False)


def ablation(train, est, cols, groups, y=None):
    """Drop one feature group at a time (and use each group alone), neighborhood holdout, first shuffle."""
    y = train.log_weekday_riders.to_numpy() if y is None else y
    sch = {"neighborhood_5fold_s0": splits(train, repeats=1, borough=False)["neighborhood_5fold_s0"]}
    full = evaluate(train, {"all": (est, cols)}, y, sch)[0].r2_log.iloc[0]
    rows = []
    for g, gcols in groups.items():
        gcols = [c for c in gcols if c in cols]
        if not gcols:
            continue
        rest = [c for c in cols if c not in gcols]
        cv = evaluate(train, {"without": (est, rest), "only": (est, gcols)}, y, sch)[0].set_index("model")
        rows.append({"group": g, "features": len(gcols), "r2_without": cv.r2_log["without"],
                     "drop_in_r2": full - cv.r2_log["without"], "r2_group_only": cv.r2_log["only"]})
    return pd.DataFrame(rows).sort_values("drop_in_r2", ascending=False), full


def lines_served(names):
    """Number of routes in the station complex name, e.g. 'Jackson Hts-Roosevelt Av (7,E,F,M,R)' -> 5."""
    return names.str.extract(r"\(([^)]*)\)")[0].str.count(",").add(1).fillna(1).astype(int)


def failure_analysis(train, pred_log, y=None):
    """Bias (mean log error; + = over-predicted) and mean |error| by station size, lines served,
    borough and closure status; plus the worst misses."""
    y = train.log_weekday_riders.to_numpy() if y is None else y
    r = train[["station_complex", "borough", "weekday_riders", "days_with_data"]].copy()
    r["predicted"] = np.round(np.expm1(pred_log))
    r["log_error"] = pred_log - y
    r["size"] = pd.qcut(r.weekday_riders, 4, labels=["quietest 25%", "25-50%", "50-75%", "busiest 25%"])
    r["lines"] = pd.cut(lines_served(r.station_complex), [0, 1, 2, 4, 30],
                        labels=["1 line", "2 lines", "3-4 lines", "5+ lines"])
    r["year"] = np.where(r.days_with_data >= MIN_DAYS, "open all year", f"open < {MIN_DAYS} days")
    parts = []
    for by in ["size", "lines", "borough", "year"]:
        g = r.groupby(by, observed=True).log_error
        parts.append(pd.DataFrame({"by": by, "group": g.mean().index.astype(str), "stations": g.size().values,
                                   "bias_log": g.mean().values, "mean_abs_error_log": g.apply(
                                       lambda e: e.abs().mean()).values}))
    table = pd.concat(parts, ignore_index=True).round(3)
    worst = pd.concat([r.nsmallest(10, "log_error").assign(kind="under-predicted"),
                       r.nlargest(10, "log_error").assign(kind="over-predicted")])
    return table, worst[["kind", "station_complex", "borough", "weekday_riders", "predicted", "log_error"]].round(3)


def backtest(train, est, cols, ids, y=None):
    """Train without the given station complexes and predict them."""
    y = train.log_weekday_riders.to_numpy() if y is None else y
    hold = train.station_complex_id.isin(ids).to_numpy()
    m = clone(est).fit(train.loc[~hold, cols], y[~hold])
    return train.loc[hold, ["station_complex", "weekday_riders"]].assign(
        predicted=np.round(np.expm1(m.predict(train.loc[hold, cols]))))


def score_candidates(train, cand, est, cols, y=None):
    """Fit on every station; predict every candidate hexagon with a 10-90% spread across trees
    (Random Forest) and rank by new riders = predicted x share of the walk area not near rail."""
    y = train.log_weekday_riders.to_numpy() if y is None else y
    final = clone(est).fit(train[cols], y)
    out = cand[["hex_id", "borough", "nta2020", "ntaname", "uncovered_share_subway", "uncovered_share_any_rail",
                "nonresidential_nta", "share_unbuilt_unlivable", "population", "jobs", "students",
                "walk_to_entrance_m", "near_any_proposal"]].copy()
    pred = final.predict(cand[cols])
    out["predicted_riders"] = np.round(np.expm1(pred))
    model = final[-1] if hasattr(final, "steps") else final
    if isinstance(model, RandomForestRegressor):   # spread across trees (only meaningful for a forest)
        x = final[:-1].transform(cand[cols])
        trees = np.stack([t.predict(x) for t in model.estimators_])
        out["predicted_p10"] = np.round(np.expm1(np.percentile(trees, 10, axis=0)))
        out["predicted_p90"] = np.round(np.expm1(np.percentile(trees, 90, axis=0)))
    out["new_riders"] = np.round(out.predicted_riders * out.uncovered_share_any_rail.fillna(0))
    out["extrapolation"] = (out.borough == "Staten Island").astype(int)
    out["eligible"] = ((out.nonresidential_nta != 1) & (out.share_unbuilt_unlivable <= 0.5)
                       & (out.extrapolation == 0)).astype(int)
    out = out.sort_values(["eligible", "new_riders"], ascending=False)
    out["rank"] = np.where(out.eligible == 1, np.arange(1, len(out) + 1), np.nan)
    return out, final

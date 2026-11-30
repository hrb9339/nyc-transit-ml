"""Transit gaps: where many people are poorly served (need), and where a new station would
add the most riders (opportunity), at night and in the weekday daytime, plus a sequence
of new stations picked one at a time.

NEED (descriptive, every hexagon; the proposal's Transit Gap Score)
  people:  night   Pop_night = R
           day     Pop_day   = W + S + a·R   (a = share of residents near home by day, default 0.5)
  access deficit f(d) from the walk to the nearest subway entrance d (data/features/walk.csv):
           0 within 400 m, rising linearly to 1 at 1,200 m and beyond
  gap_need_<window> = people x f(d), per km² of land: people per km² who live / are more
           than a comfortable walk from the subway

OPPORTUNITY (model, candidate hexagons)
  The scoring model (model_ridership.SCORING_MODEL) is trained on each time-window target
  (mean weekday entries per station complex in that window, data/ridership/station_hourly.csv,
  last 6 months) and on the 2025 daily target; each is scored with the same neighborhood /
  borough holdout and logged to experiments.csv. A candidate's new riders in a window =
  predicted riders x share of its 800 m walk area not already near rail.

PICKING STATIONS ONE AT A TIME (daily target)
  Take the eligible candidate with the most new riders; count its 800 m walk area as served
  (others' uncovered share shrinks by the overlap) and add it as a station (others' nearby-
  station competition features change, so they are re-predicted); repeat.

Writes data/model/results/:
  gap_hexes.csv     every hexagon: people, walk, need per window, and for candidates
                    predicted / new riders per window and pick order
  gap_picks.csv     the stations picked one at a time
  gap_summary.md    window model scores, top needs, top opportunities, picks
Usage:   python scripts/gap_score.py [--picks 10] [--a 0.5]
"""

import argparse
from datetime import date

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from sklearn.base import clone

from build_training_table import competition
from features_catchment import catchments
from features_common import DATA, FEATURES, RAW
from model_ridership import experiments, scoring_model
from modeling import OUT, evaluate, load_data, log_experiment

to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True).transform
WINDOWS = {   # weekday clock hours
    "am_peak": range(6, 10), "midday": range(10, 16), "pm_peak": range(16, 20),
    "night": [*range(20, 24), *range(0, 6)], "day": range(6, 20),
}
NEAR_M, FAR_M = 400, 1200


def deficit(walk_m):
    return np.clip((np.asarray(walk_m, float) - NEAR_M) / (FAR_M - NEAR_M), 0, 1)


def window_targets(train):
    h = pd.read_csv(DATA / "ridership" / "station_hourly.csv", comment="#", dtype={"station_complex_id": str})
    h = h[h.day_type == "weekday"].set_index("station_complex_id")
    out = pd.DataFrame(index=h.index)
    for w, hrs in WINDOWS.items():
        out[w] = h[[f"h{i:02d}" for i in hrs]].sum(axis=1)
    return out.reindex(train.station_complex_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", type=int, default=10)
    ap.add_argument("--a", type=float, default=0.5, help="share of residents near home in the daytime")
    args = ap.parse_args()

    d = load_data()
    train, cand = d.train, d.cand.copy()
    specs = {m: s for e in experiments(d).values() for m, s in e.items()}
    SCORING_MODEL = scoring_model(specs)
    est, cols = specs[SCORING_MODEL]

    # ---------------- opportunity: one model per time window
    targets = window_targets(train)
    windows = {"daily_2025": train.log_weekday_riders.to_numpy(),
               **{w: np.log1p(targets[w].to_numpy()) for w in WINDOWS}}
    scores, preds = [], {}
    for w, y in windows.items():
        cv, _ = evaluate(train, {f"{SCORING_MODEL}:{w}": (est, cols)}, y)
        log_experiment(cv, "time_windows", {f"{SCORING_MODEL}:{w}": (est, cols)}, target=w)
        scores.append(cv.assign(window=w))
        preds[w] = np.expm1(clone(est).fit(train[cols], y).predict(cand[cols]))
        r2 = cv[cv.scheme == "neighborhood_5fold"].r2_log.iloc[0]
        print(f"  {w:10s} held-out R² {r2:.3f}")
    scores = pd.concat(scores, ignore_index=True)

    uncovered = cand.uncovered_share_any_rail.fillna(0).to_numpy()
    for w, p in preds.items():
        cand[f"pred_{w}"] = np.round(p)
        cand[f"new_{w}"] = np.round(p * uncovered)
    cand["extrapolation"] = (cand.borough == "Staten Island").astype(int)
    cand["eligible"] = ((cand.nonresidential_nta != 1) & (cand.share_unbuilt_unlivable <= 0.5)
                        & (cand.extrapolation == 0)).astype(int)

    # ---------------- picking stations one at a time (daily target)
    g = np.load(RAW / "walk_graph.npz")
    x, y, keep = g["x"], g["y"], g["in_main"]
    graph = csr_matrix((g["data"], g["indices"], g["indptr"]), shape=(len(x), len(x)))
    keep_ids = np.flatnonzero(keep)
    tree = cKDTree(np.column_stack([x[keep], y[keep]]))
    hexf = pd.read_csv(FEATURES / "hex_features.csv", comment="#")
    cand = cand.merge(hexf[["hex_id", "center_lon", "center_lat"]], on="hex_id", how="left")
    polys, _ = catchments(cand.center_lon.values, cand.center_lat.values, graph, x, y, tree, keep_ids)
    polys = gpd.GeoSeries(polys, crs="EPSG:32618")
    areas = polys.area.to_numpy()
    cx, cy = to_utm(cand.center_lon.values, cand.center_lat.values)
    sc = pd.read_csv(DATA / "ridership" / "station_complexes.csv", comment="#", dtype={"station_complex_id": str})
    sc = sc[sc.station_complex_id.isin(train.station_complex_id)]
    sx, sy = to_utm(sc.longitude.values, sc.latitude.values)
    final = clone(est).fit(train[cols], windows["daily_2025"])

    live = cand.copy()
    unc = uncovered.copy()
    served = None
    picks, px, py = [], [], []
    for k in range(1, args.picks + 1):
        if px:   # new stations change their neighbours' competition features: re-predict
            allx, ally = np.append(sx, px), np.append(sy, py)
            live["other_stations_1km"], live["nearest_other_station_m"] = competition(cx, cy, allx, ally, False)
            pred = np.expm1(final.predict(live[cols]))
        else:
            pred = preds["daily_2025"]
        new = pred * unc
        new[(live.eligible != 1).to_numpy()] = -1
        new[[i for i, _ in picks]] = -1
        i = int(np.argmax(new))
        picks.append((i, new[i]))
        px.append(cx[i]); py.append(cy[i])
        served = polys.iloc[i] if served is None else served.union(polys.iloc[i])
        overlap = polys.intersection(served).area.to_numpy() / np.where(areas > 0, areas, 1)
        unc = uncovered * (1 - np.clip(overlap, 0, 1))
        print(f"  pick {k}: {cand.hex_id.iloc[i]} {cand.ntaname.iloc[i]} ({cand.borough.iloc[i]}): "
              f"{new[i]:,.0f} new riders")
    pick_df = pd.DataFrame([{"pick": k + 1, "hex_id": cand.hex_id.iloc[i], "borough": cand.borough.iloc[i],
                             "ntaname": cand.ntaname.iloc[i], "new_riders_when_picked": round(v),
                             "new_riders_alone": cand.new_daily_2025.iloc[i]}
                            for k, (i, v) in enumerate(picks)])
    pick_df.to_csv(OUT / "gap_picks.csv", index=False)
    cand["pick"] = cand.hex_id.map(dict(zip(pick_df.hex_id, pick_df.pick)))

    # ---------------- need: every hexagon, night and day
    demo = pd.read_csv(FEATURES / "demographics.csv", comment="#")
    stud = pd.read_csv(FEATURES / "students.csv", comment="#")[["hex_id", "students"]]
    walk = pd.read_csv(FEATURES / "walk.csv", comment="#")[["hex_id", "walk_to_entrance_m"]]
    hx = hexf[["hex_id", "borough", "land_km2"]].merge(demo[["hex_id", "population", "jobs"]], on="hex_id") \
        .merge(stud, on="hex_id").merge(walk, on="hex_id")
    hx["deficit"] = deficit(hx.walk_to_entrance_m).round(3)
    land = hx.land_km2.where(hx.land_km2 > 0.05)
    hx["pop_night"] = hx.population
    hx["pop_day"] = hx.jobs + hx.students + args.a * hx.population
    for w in ["night", "day"]:
        hx[f"underserved_{w}"] = np.round(hx[f"pop_{w}"] * hx.deficit)
        hx[f"gap_need_{w}"] = np.round(hx[f"underserved_{w}"] / land)
    keepc = ["hex_id", "eligible", "extrapolation", "uncovered_share_any_rail", "pick",
             *[f"pred_{w}" for w in windows], *[f"new_{w}" for w in windows]]
    hx = hx.merge(cand[keepc], on="hex_id", how="left")
    hx.to_csv(OUT / "gap_hexes.csv", index=False)

    # ---------------- summary
    nb = scores[scores.scheme == "neighborhood_5fold"].set_index("window")
    lobo = scores[scores.scheme == "leave_one_borough_out"].set_index("window")
    tab = pd.DataFrame({"share_of_weekday_entries": None, "r2_neighborhoods": nb.r2_log,
                        "r2_boroughs": lobo.r2_log, "spearman": nb.spearman,
                        "median_abs_pct_err": nb.median_abs_pct_err})
    tot = targets.sum()
    tab["share_of_weekday_entries"] = [None] + [tot[w] / tot[["am_peak", "midday", "pm_peak", "night"]].sum()
                                               for w in WINDOWS]
    el = hx[hx.eligible == 1]
    fmt = lambda df: df.round(3).to_markdown()
    agree = len(set(el.nlargest(20, "new_night").hex_id) & set(el.nlargest(20, "new_day").hex_id))
    lines = [
        f"# Transit gaps ({date.today().isoformat()})", "",
        f"Need = people more than a comfortable walk from the subway (0 within {NEAR_M} m, full at {FAR_M} m+), "
        f"per km²; night = residents, day = workers + students + {args.a} x residents. Opportunity = new riders "
        f"a station would add ({SCORING_MODEL}, one model per time window).", "",
        "## Time-window models (held-out scores)", "", fmt(tab), "",
        "The daily_2025 target is the 2025 mean; the windows use the last 6 months of hourly data "
        "(data/ridership/station_hourly.csv).", "",
        "## Highest need (underserved people)", "",
        "Night (residents):", "",
        fmt(hx.nlargest(10, "underserved_night")[["hex_id", "borough", "population", "walk_to_entrance_m",
                                                   "underserved_night", "gap_need_night"]].set_index("hex_id")), "",
        "Day (workers + students + a x residents):", "",
        fmt(hx.nlargest(10, "underserved_day")[["hex_id", "borough", "jobs", "students", "walk_to_entrance_m",
                                                 "underserved_day", "gap_need_day"]].set_index("hex_id")), "",
        f"## Highest opportunity by window (eligible candidates)", "",
        f"Top 20 sites shared between the night and day windows: **{agree} of 20**.", "",
        fmt(pd.DataFrame({w: el.nlargest(10, f"new_{w}").hex_id.values for w in windows})), "",
        f"## Stations picked one at a time (daily, {SCORING_MODEL})", "",
        "Each pick counts its 800 m walk area as served and becomes competition for its neighbours, so later "
        "picks are spread out instead of clustering.", "",
        fmt(pick_df.set_index("pick")), "",
    ]
    (OUT / "gap_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT.relative_to(DATA.parent)}/: gap_hexes.csv, gap_picks.csv, gap_summary.md")


if __name__ == "__main__":
    main()

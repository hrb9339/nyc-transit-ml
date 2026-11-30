"""Report figures, drawn only from the files in data/model/results/ (so every figure matches
the logged numbers). Run after model_ridership.py, gap_score.py and analysis_rigor.py.

Writes PNG + PDF figures to data/model/results/figures/ (or --out).
Usage:   python scripts/make_figures.py [--out DIR]
"""

import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from features_common import DATA, HEXGRID  # noqa: E402
from modeling import OUT, lines_served  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False})
C = {"base": "#9aa3b2", "hex": "#4C78A8", "walk": "#72B7B2", "net": "#E45756", "access": "#F58518",
     "drm": "#B279A2", "gbm": "#54A24B"}
LADDER = [  # (model, label, colour)
    ("mean", "Mean", "base"), ("people", "People in hexagon (1 feature)", "base"),
    ("floor_area_walk", "Floor area in walk area (1 feature)", "base"),
    ("linear", "Ridge, hexagon", "hex"), ("rf", "Random Forest, hexagon", "hex"), ("gbm", "Boosting, hexagon", "gbm"),
    ("linear_walk", "Ridge, 800 m walk area", "walk"), ("rf_walk", "Random Forest, walk area", "walk"),
    ("rf_net", "Random Forest + network (service)", "net"), ("drm", "Direct ridership model + service", "drm"),
    ("rf_access", "Random Forest + access only", "access"), ("linear_access", "Ridge + access only", "access"),
    ("avg_access", "Average + access only", "access"),
    ("rf_walk_exact", "Random Forest, exact walk area", "walk"),
    ("avg_access_exact", "Average + access + exact walk area (scoring)", "access"),
]


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}")


def ladder(out):
    cv = pd.read_csv(OUT / "cv_metrics.csv")
    nb = cv[cv.scheme == "neighborhood_5fold"].set_index("model")
    lb = cv[cv.scheme == "leave_one_borough_out"].set_index("model")
    rows = [r for r in LADDER if r[0] in nb.index]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    yy = np.arange(len(rows))[::-1]
    ax.barh(yy + 0.2, [nb.r2_log[m] for m, _, _ in rows], 0.38, xerr=[nb.r2_log_sd[m] for m, _, _ in rows],
            color=[C[c] for _, _, c in rows], label="neighborhoods held out (mean ± sd, 3 shuffles)")
    ax.barh(yy - 0.2, [lb.r2_log[m] for m, _, _ in rows], 0.38, color=[C[c] for _, _, c in rows], alpha=0.45,
            label="boroughs held out")
    ax.set_yticks(yy, [lab for _, lab, _ in rows])
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("held-out R² (log weekday entries)")
    ax.set_xlim(-0.25, 0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.14), ncol=2, frameon=False)
    ax.set_title("Each experiment adds one thing")
    save(fig, out, "fig_model_ladder")


def backtests(out):
    bt = pd.read_csv(OUT / "backtests.csv")
    order = [m for m in ["rf", "rf_net", "drm", "rf_access", "linear_access", "avg_access", "avg_access_exact"]
             if m in set(bt.model)]
    piv = bt.pivot(index="model", columns="event", values="error_pct").reindex(order)
    cv = pd.read_csv(OUT / "cv_metrics.csv").query("scheme == 'neighborhood_5fold'").set_index("model").r2_log
    names = {"rf": "RF\nhexagon", "rf_net": "RF\n+service", "drm": "DRM\n+service", "rf_access": "RF\n+access",
             "linear_access": "Ridge\n+access", "drm_access": "DRM\n+access", "avg_access": "Average\n+access",
             "avg_access_exact": "Average\n+access\n+exact"}
    fig, ax = plt.subplots(figsize=(6, 2.8))
    x = np.arange(len(order))
    for i, (ev, col) in enumerate(zip(piv.columns, ["#4C78A8", "#F58518"])):
        bars = ax.bar(x + (i - 0.5) * 0.38, piv[ev], 0.38, label=ev, color=col)
        ax.bar_label(bars, fmt="%+d", fontsize=6, padding=1)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x, [f"{names.get(m, m)}\nR² {cv.get(m, np.nan):.2f}" for m in order], fontsize=7)
    ax.set_ylabel("predicted / actual − 1 (%)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
    ax.set_title("Stations held out and predicted as if new: service features fail", pad=22)
    save(fig, out, "fig_backtests")


def hub_bias(out):
    oof = pd.read_csv(OUT / "oof_predictions.csv")
    lines = pd.cut(lines_served(oof.station_complex), [0, 1, 2, 4, 30], labels=["1", "2", "3-4", "5+"])
    y = np.log1p(oof.weekday_riders)
    fig, ax = plt.subplots(figsize=(4, 2.6))
    x = np.arange(4)
    models = [m for m in [("rf", "Random Forest, hexagon"), ("drm", "Direct ridership + service"),
                          ("avg_access_exact", "Scoring model (access + exact walk area)")] if f"pred_{m[0]}" in oof]
    for i, (m, lab) in enumerate(models):
        bias = (np.log1p(oof[f"pred_{m}"]) - y).groupby(lines, observed=True).mean()
        ax.bar(x + (i - 1) * 0.27, bias.values, 0.27, label=lab,
               color=[C["hex"], C["drm"], C["access"]][i])
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x, ["1 line", "2 lines", "3-4 lines", "5+ lines"])
    ax.set_ylabel("mean held-out error (log)\n< 0 = under-predicted")
    ax.legend(frameon=False, fontsize=6)
    ax.set_title("Transfer hubs: where the area-only model fails")
    save(fig, out, "fig_hub_bias")


def ablation(out):
    p = OUT / "ablation.csv"
    if not p.exists():
        return
    a = pd.read_csv(p).sort_values("drop_in_r2")
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.barh(a.group, a.drop_in_r2, color=np.where(a.drop_in_r2 > 0, "#4C78A8", "#bbb"))
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("drop in held-out R² when the group is removed")
    ax.set_title("Ablation by feature group (scoring model)")
    save(fig, out, "fig_ablation")


def windows(out):
    h = json.loads((DATA / "ridership" / "hourly_web.json").read_text())
    g = pd.read_csv(OUT / "experiments.csv")
    g = g[(g.experiment == "time_windows") & (g.scheme == "neighborhood_5fold")]
    g = g.drop_duplicates("target", keep="last").set_index("target").r2_log   # newest scoring model's run
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6, 2.4), gridspec_kw={"width_ratios": [1.6, 1]})
    a1.bar(range(24), np.array(h["citywide"]["weekday"]) / 1000, color="#4C78A8")
    for lo, hi, lab in [(6, 10, "AM"), (10, 16, "midday"), (16, 20, "PM")]:
        a1.axvspan(lo - 0.5, hi - 0.5, color="#000", alpha=0.04)
        a1.text((lo + hi) / 2 - 0.5, a1.get_ylim()[1] * 0.92, lab, ha="center", fontsize=6)
    a1.set_xlabel("hour of day (weekday)")
    a1.set_ylabel("entries, thousands")
    a1.set_title(f"Citywide entries, {h['period']}")
    order = [w for w in ["am_peak", "midday", "pm_peak", "night", "day", "daily_2025"] if w in g.index]
    lab = {"am_peak": "AM peak 6-10", "midday": "midday 10-16", "pm_peak": "PM peak 16-20", "night": "night 20-6",
           "day": "day 6-20", "daily_2025": "daily (2025)"}
    a2.barh([lab[w] for w in order[::-1]], [g[w] for w in order[::-1]], color="#F58518")
    a2.set_xlabel("held-out R²")
    a2.set_title("Model per time window")
    save(fig, out, "fig_time_windows")


def shift(out):
    sh = pd.read_csv(OUT / "rigor_shift_candidates.csv")
    q = pd.read_csv(OUT / "rigor_novelty_error.csv")
    st = pd.read_csv(OUT / "rigor_shift_stations.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6, 2.4))
    a1.scatter(st.novelty, st.abs_error_log, s=4, color="#E45756", alpha=0.35)
    a1.plot(q.novelty_mean, q.mean_abs_error_log, "o-", color="#8b1a1a", label="quintile mean")
    a1.legend(frameon=False)
    a1.set_xlabel("novelty (distance to similar stations)")
    a1.set_ylabel("mean held-out |error| (log)")
    a1.set_title("Error grows with novelty (stations)")
    bins = np.linspace(0, max(sh.novelty.max(), st.novelty.max()), 40)
    a2.hist(st.novelty, bins=bins, color="#4C78A8", alpha=0.7, label="stations (held out)", density=True)
    a2.hist(sh.novelty, bins=bins, color="#F58518", alpha=0.6, label="candidate sites", density=True)
    lim = sh[sh.out_of_range == 1].novelty.min()
    a2.axvline(lim, color="black", lw=0.8, ls="--", label="95th pct of stations")
    a2.set_xlabel("novelty")
    a2.set_title("Candidates beyond the training range")
    a2.legend(frameon=False)
    save(fig, out, "fig_shift")


def learning(out):
    lc = pd.read_csv(OUT / "rigor_learning_curve.csv")
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.errorbar(lc.train_stations, lc["mean"], yerr=lc["std"], fmt="o-", color="#4C78A8", capsize=2)
    ax.set_xlabel("training stations per fold")
    ax.set_ylabel("held-out R²")
    ax.set_title("Learning curve (scoring model)")
    save(fig, out, "fig_learning_curve")


def pdp(out):
    p = pd.read_csv(OUT / "rigor_partial_dependence.csv")
    feats = p.feature.unique()
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.6))
    names = {"net_jobs_30min": ("jobs reachable in 30 min (millions)", 1e6),
             "net_reach_30min": ("stations reachable in 30 min", 1),
             "nearest_other_station_m": ("nearest other station (m)", 1), "other_stations_1km": ("other stations within 1 km", 1),
             "retail_floor_m2": ("retail floor area in hexagon (1,000 m²)", 1e3),
             "ex_retail_floor_m2": ("retail floor area within an 800 m walk (1,000 m²)", 1e3),
             "ex_jobs": ("jobs within an 800 m walk (1,000s)", 1e3),
             "ex_population": ("residents within an 800 m walk (1,000s)", 1e3),
             "share_commute_drive_alone": ("share commuting by car (alone)", 1), "floor_area_m2": ("floor area (1,000 m²)", 1e3),
             "com_floor_m2": ("commercial floor area (1,000 m²)", 1e3), "km_to_midtown": ("km to Midtown", 1)}
    for ax, f in zip(axes.flat, feats):
        s = p[p.feature == f]
        lab, div = names.get(f, (f, 1))
        ax.plot(s.value / div, s.pred_riders / 1000, color="#4C78A8")
        ax.set_title(lab, fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(feats):]:
        ax.axis("off")
    fig.supylabel("predicted weekday entries (k)", fontsize=7)
    fig.suptitle("Partial dependence, scoring model", fontsize=9)
    fig.tight_layout()
    save(fig, out, "fig_partial_dependence")


def gap_map(out):
    hexes = gpd.read_file(HEXGRID)[["hex_id", "geometry"]]
    gh = pd.read_csv(OUT / "gap_hexes.csv")
    picks = pd.read_csv(OUT / "gap_picks.csv")
    cp = pd.read_csv(OUT / "candidate_predictions.csv")
    g = hexes.merge(gh, on="hex_id").merge(cp[["hex_id", "out_of_range"]], on="hex_id", how="left").to_crs(32618)
    lines = gpd.read_file(DATA / "subway-lines.geojson").to_crs(32618)

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4))
    vmax = max(g.gap_need_night.quantile(0.98), g.gap_need_day.quantile(0.98))
    for ax, col, title in [(axes[0], "gap_need_night", "Night: residents"),
                           (axes[1], "gap_need_day", "Day: workers + students + ½ residents")]:
        g.plot(column=col, cmap="magma", vmin=0, vmax=vmax, ax=ax, linewidth=0, missing_kwds={"color": "#e8e8e8"})
        lines.plot(ax=ax, color="#7fd3ff", linewidth=0.35)
        ax.set_title(title)
        ax.set_axis_off()
    sm = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(0, vmax))
    fig.colorbar(sm, ax=axes, shrink=0.7, label="people per km² beyond a comfortable walk")
    fig.suptitle("Transit Gap Score (need): who is far from the subway", fontsize=9)
    save(fig, out, "fig_need_maps")

    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    el = g.eligible == 1
    g[g.eligible.isna()].plot(ax=ax, color="#d9d9d9", linewidth=0)                 # has a station
    g[g.eligible == 0].plot(ax=ax, color="#f2f2f2", linewidth=0)                    # not ranked
    g[el].plot(column="new_daily_2025", cmap="viridis", ax=ax, linewidth=0, legend=True,
               legend_kwds={"shrink": 0.6, "label": "new weekday riders"})
    g[el & (g.out_of_range == 1)].boundary.plot(ax=ax, color="black", linewidth=0.35, linestyle=":")
    lines.plot(ax=ax, color="#555", linewidth=0.3)
    pk = g[g.pick.notna()]
    for _, r in pk.iterrows():
        c = r.geometry.centroid
        ax.annotate(str(int(r.pick)), (c.x, c.y), fontsize=6, color="white", ha="center", va="center", fontweight="bold",
                    bbox=dict(boxstyle="circle,pad=0.15", fc="#d62728", ec="none"))
    ax.set_title("Opportunity: new riders a station would add\n"
                 "(red = picked one at a time; dotted = outside training range)", fontsize=8)
    ax.set_axis_off()
    save(fig, out, "fig_opportunity_map")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT / "figures")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for f in [ladder, backtests, hub_bias, ablation, windows, shift, learning, pdp, gap_map]:
        try:
            f(out)
        except FileNotFoundError as e:
            print(f"  skipped {f.__name__}: {e}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

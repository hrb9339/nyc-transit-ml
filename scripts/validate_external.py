"""Do our results agree with transit plans made by others? Two external checks.

A. PLANNED LINES (data/proposals.geojson: Interborough Express, Second Avenue Subway Phase 2,
   Utica Avenue). Are our top candidate sites, the stations picked one at a time, and the
   highest-need hexagons closer to these alignments than chance? Null = the same number of
   hexagons drawn at random from the same pool, 20,000 times.

B. THE MTA'S OWN EVALUATION. The MTA 2025-2044 20-Year Needs Assessment, Appendix 06
   (Comparative Evaluation), forecasts 2045 ridership for each potential expansion project.
   Every metric is parsed from the PDF's text (no number retyped). Each project inside the
   five boroughs that adds stations is located from OpenStreetMap: named station
   intersections, or its alignment (a disused branch, a proposed line). The hexagons whose
   centers lie within 800 m of that geometry are the project's area. We then ask how our
   need map and our opportunity scores rate each project's area, and whether projects the
   MTA forecasts more new riders for also score higher with us.

Writes:  data/model/published/mta_2045_projects.csv   parsed MTA metrics + where each project is
         data/model/results/external_planned_lines.csv
         data/model/results/external_mta_projects.csv
         data/model/results/external_summary.md
Usage:   python scripts/validate_external.py   (after gap_score.py; needs data/raw/NewYork.osm.pbf and the
         MTA PDF, downloaded on first run)
"""

import re
from datetime import date

import geopandas as gpd
import numpy as np
import osmium
import pandas as pd
import shapely
from scipy.stats import spearmanr
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point

from features_common import DATA, FEATURES, MODEL_DIR, RAW, UTM, fetch, load_hexes
from modeling import OUT

MTA_PDF_URL = "https://future.mta.info/documents/20-YearNeedsAssessment_ComparativeEvaluation.pdf"
MTA_PDF = RAW / "research" / "mta_20yr_comparative_evaluation.pdf"
MANHATTAN = (-74.03, 40.70, -73.90, 40.88)
PUBLISHED = MODEL_DIR / "published"
NEAR_M = 800
DRAWS = 20_000
SEED = 0

# Projects inside NYC that add stations or a new line, with where they are. `stated` = the location
# words the MTA document uses; `geometry` = how we locate it. Projects without new access (capacity,
# yards, busway, Nostrand junction), outside NYC, or without a stated location are listed as skipped.
PROJECTS = {
    "Interborough Express": dict(page=14, stated="existing freight corridor between Brooklyn and Queens",
                                 geometry=("proposal", "ibx")),
    "Second Avenue Subway South to Houston": dict(
        page=23, stated="new stations at 55th, 42nd, 34th, 23rd, 14th and Houston Streets (Second Avenue)",
        geometry=("intersections", [("2nd Avenue", "East 55th Street"), ("2nd Avenue", "East 42nd Street"),
                                    ("2nd Avenue", "East 34th Street"), ("2nd Avenue", "East 23rd Street"),
                                    ("2nd Avenue", "East 14th Street"), ("2nd Avenue", "East Houston Street")],
                  MANHATTAN)),
    "Second Avenue Subway West Extension 125th Street/Broadway": dict(
        page=24, stated="west along 125th Street to Broadway-125th St, three new stations",
        geometry=("railway", "125th Street Subway", None)),
    "Tenth Av Station on the 7 Line": dict(page=32, stated="41 Street and 10 Avenue",
                                           geometry=("intersections", [("10th Avenue", "West 41st Street")], MANHATTAN)),
    "New Lots Avenue 3 Line Extension Flatlands": dict(
        page=16, stated="new terminal at Flatlands Avenue and Linwood Street/Elton Street",
        geometry=("intersections", [("Flatlands Avenue", "Linwood Street"), ("Flatlands Avenue", "Elton Street")],
                  None)),
    "Utica Alt B: Subway to Kings Plaza": dict(page=35, stated="subway extension along Utica Avenue to Kings Plaza",
                                               geometry=("proposal", "utica")),
    "Rockaway Beach Branch Reactivation New York City Transit": dict(
        page=21, stated="6-mile former LIRR right-of-way in Central Queens, up to four new stations",
        # OSM names only part of the right-of-way; the rest is unnamed disused/abandoned rail, which is the only
        # disused rail in this Rego Park - Ozone Park corridor.
        geometry=("railway", "Rockaway Beach Branch", (-73.862, 40.672, -73.832, 40.726))),
    "Hudson Line to Penn Station": dict(page=12, stated="one potential new station in Harlem (125th Street and Broadway)",
                                        geometry=("intersections", [("Broadway", "West 125th Street")], MANHATTAN)),
    "W to Red Hook": dict(page=37, stated="new stations at Columbia St, Atlantic Basin and Red Hook",
                          geometry=("named_node", "Red Hook / Atlantic Basin")),
}
SKIPPED = {
    "Lower Montauk Branch Reactivation": "alignment not identifiable in OpenStreetMap (mapped as freight tracks)",
    "Elmhurst Station (LIRR)": "location given only as the former Elmhurst station",
    "Sunnyside Station (LIRR)": "location given only as the Sunnyside/Long Island City area",
    "Staten Island North Shore Bus Rapid Transit": "Staten Island: no training stations, so no opportunity score",
    "Staten Island West Shore Bus Rapid Transit": "Staten Island: no training stations, so no opportunity score",
    "Utica Alt A: BRT (Kings Plaza to Woodhull Hospital)": "bus rapid transit, no stations (Alt B covers the corridor)",
    "Utica Alt C: Subway to Church Avenue and BRT": "same corridor as Alt B",
    "Ridgewood Busway": "busway, no new access",
    "Utica Nostrand Junction Capacity Improvements": "capacity, no new access",
}


# ---------------------------------------------------------------- MTA metrics from the PDF text

def mta_pages():
    if not MTA_PDF.exists():
        fetch(MTA_PDF_URL, MTA_PDF)
    from pypdf import PdfReader
    return [re.sub(r"\s+", " ", p.extract_text() or "") for p in PdfReader(str(MTA_PDF)).pages]


def parse_metrics(text):
    num = lambda pat: (lambda m: float(m.group(1).replace(",", "")) if m else np.nan)(re.search(pat, text))
    cost = re.search(r"Construction Cost \(2027\): \$([\d.,]+) (billion|million)", text)
    return {
        "daily_ridership_2045": num(r"Daily Ridership \(2045\): ([\d,]+)"),
        "new_daily_riders_2045": num(r"New Daily Riders \(2045\): ([\d,]+)"),
        "riders_from_equity_areas_2045": num(r"Riders from Equity Areas \(2045\): ([\d,]+)"),
        "minutes_saved_per_trip": num(r"Travel Time Saved Per Trip \(minutes\): ?([\d.]+)"),
        "construction_cost_musd_2027": (float(cost.group(1).replace(",", "")) * (1000 if cost.group(2) == "billion" else 1))
        if cost else np.nan,
    }


# ---------------------------------------------------------------- locating projects in OpenStreetMap

class Collector(osmium.SimpleHandler):
    def __init__(self, streets, railways, nodes):
        super().__init__()
        self.streets, self.railways, self.nodes = set(streets), set(railways), set(nodes)
        self.street_nodes = {s: {} for s in self.streets}     # name -> {node id: (lon, lat)}
        self.rail_lines = {r: [] for r in self.railways}
        self.named = {}

    def way(self, w):
        n = w.tags.get("name")
        if n in self.streets and "highway" in w.tags:
            for nd in w.nodes:
                if nd.location.valid():
                    self.street_nodes[n][nd.ref] = (nd.location.lon, nd.location.lat)
        unnamed_disused = n is None and w.tags.get("railway") in ("disused", "abandoned")
        if (n in self.railways or unnamed_disused) and "railway" in w.tags and w.tags.get("railway") != "platform":
            key = n if n in self.railways else "_unnamed_disused"
            pts = [(nd.location.lon, nd.location.lat) for nd in w.nodes if nd.location.valid()]
            if len(pts) >= 2:
                self.rail_lines.setdefault(key, []).append(pts)

    def node(self, n):
        nm = n.tags.get("name")
        if nm in self.nodes:
            self.named[nm] = (n.location.lon, n.location.lat)


def locate(projects):
    streets, railways, nodes = set(), set(), set()
    for p in projects.values():
        kind, *arg = p["geometry"]
        if kind == "intersections":
            for a, b in arg[0]:
                streets |= {a, b}
        elif kind == "railway":
            railways.add(arg[0])
        elif kind == "named_node":
            nodes.add(arg[0])
    c = Collector(streets, railways, nodes)
    c.apply_file(str(RAW / "NewYork.osm.pbf"), locations=True)
    props = gpd.read_file(DATA / "proposals.geojson").set_index("id")

    geoms, notes = {}, {}
    for name, p in projects.items():
        kind, *arg = p["geometry"]
        if kind == "proposal":
            geoms[name] = props.geometry[arg[0]]
        elif kind == "intersections":
            pts, box = [], arg[1]
            for a, b in arg[0]:
                shared = set(c.street_nodes[a]) & set(c.street_nodes[b])
                xy = np.array([c.street_nodes[a][k] for k in shared]).reshape(-1, 2)
                if box is not None:   # the same street names exist in other boroughs
                    xy = xy[(xy[:, 0] >= box[0]) & (xy[:, 0] <= box[2]) & (xy[:, 1] >= box[1]) & (xy[:, 1] <= box[3])]
                if len(xy):
                    pts.append(Point(xy.mean(axis=0)))
                else:
                    notes[name] = notes.get(name, "") + f"no OSM intersection {a} x {b}; "
            geoms[name] = MultiPoint(pts) if pts else None
        elif kind == "railway":
            lines = [LineString(l) for l in c.rail_lines.get(arg[0], [])]
            if arg[1]:   # a corridor box: keep named segments in it, plus unnamed disused rail inside it
                box = shapely.box(*arg[1])
                lines = [l for l in lines if l.intersects(box)]
                lines += [l for l in map(LineString, c.rail_lines.get("_unnamed_disused", [])) if box.contains(l)]
            geoms[name] = MultiLineString(lines) if lines else None
        elif kind == "named_node":
            geoms[name] = Point(c.named[arg[0]]) if arg[0] in c.named else None
        if geoms[name] is None:
            notes[name] = notes.get(name, "") + "not found in OpenStreetMap"
    return geoms, notes


# ---------------------------------------------------------------- A. planned lines

def planned_lines(cand, gh, prop_hex):
    rng = np.random.default_rng(SEED)
    rows = []
    eligible = cand[cand.eligible == 1].sort_values("new_riders", ascending=False)
    picks = pd.read_csv(OUT / "gap_picks.csv").hex_id.tolist()
    sets = {f"top {k} sites by new riders": (eligible.hex_id.head(k).tolist(), eligible.hex_id.tolist()) for k in (10, 20, 50)}
    sets["10 stations picked one at a time"] = (picks, eligible.hex_id.tolist())
    for w in ("night", "day"):
        order = gh.sort_values(f"gap_need_{w}", ascending=False).hex_id
        sets[f"top 50 hexagons by {w} need"] = (order.head(50).tolist(), gh.hex_id.tolist())
    near = prop_hex.set_index("hex_id")
    for label, (ids, pool) in sets.items():
        for line in ["near_any_proposal", "near_ibx", "near_sas2", "near_utica"]:
            obs = near.loc[ids, line].mean()
            pool_v = near.loc[pool, line].to_numpy()
            null = np.array([pool_v[rng.choice(len(pool_v), len(ids), replace=False)].mean() for _ in range(DRAWS)])
            rows.append({"set": label, "line": line.replace("near_", ""), "share_within_800m": obs,
                         "chance_share": null.mean(), "ratio_to_chance": obs / null.mean() if null.mean() else np.nan,
                         "p_value": (np.sum(null >= obs) + 1) / (DRAWS + 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- B. MTA projects

def main():
    PUBLISHED.mkdir(parents=True, exist_ok=True)
    pages = mta_pages()
    hexes = load_hexes()
    gh = pd.read_csv(OUT / "gap_hexes.csv")
    cand = pd.read_csv(OUT / "candidate_predictions.csv")
    prop_hex = pd.read_csv(FEATURES / "proposals.csv", comment="#")

    # ---- A
    print("A. planned lines")
    pl = planned_lines(cand, gh, prop_hex)
    pl.round(4).to_csv(OUT / "external_planned_lines.csv", index=False)

    # ---- B: MTA metrics, parsed
    print("B. MTA projects")
    recs = []
    for name, p in PROJECTS.items():
        text = pages[p["page"] - 1]
        assert any(w in text for w in name.split(":")[0].split()[:2]), f"{name}: page {p['page']} does not mention it"
        recs.append({"project": name, "pdf_page": p["page"], "location_stated": p["stated"], **parse_metrics(text)})
    mta = pd.DataFrame(recs)
    mta["share_riders_equity_areas"] = (mta.riders_from_equity_areas_2045 / mta.daily_ridership_2045).round(3)

    geoms, notes = locate(PROJECTS)
    hx = hexes.to_crs(UTM)
    centers = gpd.GeoSeries(gpd.points_from_xy(hexes.center_lon, hexes.center_lat), crs="EPSG:4326").to_crs(UTM)
    gh = gh.set_index("hex_id")
    cand = cand.set_index("hex_id")
    elig = cand[cand.eligible == 1]
    opp_pct = elig.new_riders.rank(pct=True)
    need_pct = {w: gh[f"gap_need_{w}"].fillna(0).rank(pct=True) for w in ("night", "day")}
    top50 = set(elig.new_riders.nlargest(50).index)

    rows, located = [], []
    for name in PROJECTS:
        g = geoms[name]
        if g is None:
            rows.append({"project": name, "hexagons": 0, "note": notes.get(name, "")})
            continue
        g_utm = gpd.GeoSeries([g], crs="EPSG:4326").to_crs(UTM).iloc[0]
        ids = hexes.hex_id[centers.distance(g_utm) <= NEAR_M].tolist()
        c_ids = [i for i in ids if i in elig.index]
        located.append({"project": name, "geometry": g})
        rows.append({
            "project": name, "hexagons": len(ids),
            "share_with_station_already": round(1 - sum(i in cand.index for i in ids) / max(len(ids), 1), 3),
            "eligible_candidates": len(c_ids),
            "need_night_pctile": need_pct["night"].reindex(ids).mean(),
            "need_day_pctile": need_pct["day"].reindex(ids).mean(),
            "our_opportunity_pctile": opp_pct.reindex(c_ids).mean() if c_ids else np.nan,
            "our_best_new_riders": elig.new_riders.reindex(c_ids).max() if c_ids else np.nan,
            "in_our_top50": sum(i in top50 for i in c_ids),
            "note": notes.get(name, ""),
        })
    ours = pd.DataFrame(rows)
    proj = mta.merge(ours, on="project")
    gpd.GeoDataFrame(located, crs="EPSG:4326").to_file(PUBLISHED / "mta_2045_projects.geojson", driver="GeoJSON")
    keep_mta = ["project", "pdf_page", "location_stated", "daily_ridership_2045", "new_daily_riders_2045",
                "riders_from_equity_areas_2045", "share_riders_equity_areas", "minutes_saved_per_trip",
                "construction_cost_musd_2027"]
    header = ("# MTA 2025-2044 20-Year Needs Assessment, Appendix 06 Comparative Evaluation: potential expansion\n"
              f"# projects inside NYC that add stations. Parsed from the PDF text by scripts/validate_external.py\n"
              f"# on {date.today().isoformat()}. Source: {MTA_PDF_URL}\n"
              "# pdf_page = page of the 37-page appendix PDF; location_stated = the document's own words.\n"
              "# Skipped projects: " + "; ".join(f"{k} ({v})" for k, v in SKIPPED.items()) + "\n")
    with open(PUBLISHED / "mta_2045_projects.csv", "w", encoding="utf-8", newline="") as f:
        f.write(header)
        proj[keep_mta].to_csv(f, index=False, lineterminator="\n")
    proj.round(3).to_csv(OUT / "external_mta_projects.csv", index=False)

    # Do the MTA's forecasts and our scores agree across projects?
    ok = proj.dropna(subset=["our_opportunity_pctile"])
    agree = {
        "MTA new daily riders vs our opportunity percentile": spearmanr(ok.new_daily_riders_2045, ok.our_opportunity_pctile),
        "MTA share of riders from equity areas vs our night need percentile":
            spearmanr(proj.share_riders_equity_areas, proj.need_night_pctile, nan_policy="omit"),
        "MTA share of riders from equity areas vs our day need percentile":
            spearmanr(proj.share_riders_equity_areas, proj.need_day_pctile, nan_policy="omit"),
    }
    agree_df = pd.DataFrame([{"comparison": k, "spearman": v.statistic, "p_value": v.pvalue,
                              "projects": len(ok) if "opportunity" in k else proj.need_night_pctile.notna().sum()}
                             for k, v in agree.items()])

    fmt = lambda df: df.round(3).to_markdown(index=False)
    any_rows = pl[pl.line == "any_proposal"].drop(columns="line")
    md = [f"# External checks ({date.today().isoformat()})", "",
          "## A. Do our top sites sit near the planned lines?", "",
          f"Share of hexagons whose center is within {NEAR_M} m of the Interborough Express, Second Avenue Subway "
          f"Phase 2 or Utica Avenue alignments, against the share expected if the same number were drawn at random "
          f"from the same pool ({DRAWS:,} draws; candidate sets from eligible candidates, need sets from all hexagons).",
          "", fmt(any_rows), "", "By line: `external_planned_lines.csv`.", "",
          "## B. How do we rate the MTA's own expansion candidates?", "",
          "MTA 2025-2044 20-Year Needs Assessment, Comparative Evaluation (2045 forecasts, parsed from the PDF). "
          f"Project area = hexagons within {NEAR_M} m of the project's stations or alignment (OpenStreetMap). "
          "Percentiles: need among all hexagons, opportunity among eligible candidates (1 = highest).", "",
          fmt(proj[["project", "new_daily_riders_2045", "share_riders_equity_areas", "hexagons",
                    "share_with_station_already", "need_night_pctile", "need_day_pctile",
                    "our_opportunity_pctile", "our_best_new_riders", "in_our_top50"]]), "",
          "Agreement across projects (Spearman; few projects, so read as descriptive):", "", fmt(agree_df), "",
          "Skipped: " + "; ".join(f"{k} ({v})" for k, v in SKIPPED.items()) + ".", ""]
    if notes:
        md += ["Location notes: " + "; ".join(f"{k}: {v}" for k, v in notes.items()), ""]
    (OUT / "external_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(any_rows.round(3).to_string(index=False))
    print(proj[["project", "new_daily_riders_2045", "hexagons", "need_night_pctile", "our_opportunity_pctile",
                "our_best_new_riders", "in_our_top50", "note"]].round(2).to_string(index=False))
    print(agree_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

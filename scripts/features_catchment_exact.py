"""What is within an 800 m walk, counted from the original fine-grained data.

scripts/features_catchment.py carries hexagon values onto each walking catchment by area,
which assumes people, jobs and floor area are spread evenly inside each 500 m hexagon: a
smoothed copy of the hexagon features. This counts them directly:

  - people and jobs: 2020 Census blocks (population) and LODES8 workplace jobs, each block's
    counts split by the share of the block's area inside the catchment (blocks are small,
    typically one city block, so this is close to exact);
  - buildings: every PLUTO tax lot whose center point lies inside the catchment (floor area by
    use, housing units, buildings, lot area).

Same catchments as features_catchment.py (800 m along the OpenStreetMap walking network) for
the same points: every subway station complex and every candidate hexagon center.

Writes:  data/model/catchment_exact_stations.csv    one row per station complex, ex_* columns
         data/model/catchment_exact_candidates.csv  one row per candidate hexagon
Usage:   python scripts/features_catchment_exact.py   (after features_walk.py; downloads the Census
         blocks, LODES and PLUTO once, ~250 MB, into data/raw/)
"""

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from features_catchment import catchments
from features_common import DATA, FEATURES, MODEL_DIR, RAW, UTM, write_features
from features_demographics import LODES_PAGE, TIGER_PAGE, load_blocks, load_jobs
from features_landuse import PLUTO_PAGE, SQFT_TO_M2, load_lots

MODEL = MODEL_DIR
LODES_YEAR = 2021
FLOOR = {"ex_floor_area_m2": "bldgarea", "ex_res_floor_m2": "resarea", "ex_com_floor_m2": "comarea",
         "ex_office_floor_m2": "officearea", "ex_retail_floor_m2": "retailarea", "ex_industrial_floor_m2": "factryarea"}


def count(polys, ids, blocks, lots):
    ws = gpd.GeoDataFrame({"pid": ids}, geometry=polys, crs=UTM)
    area_km2 = ws.set_index("pid").area / 1e6

    # Blocks: split each block's people and jobs by the share of its area inside the catchment.
    ov = gpd.overlay(ws, blocks[["population", "jobs", "block_m2", "geometry"]], how="intersection",
                     keep_geom_type=True)
    share = ov.area / ov.block_m2
    people = (ov.population * share).groupby(ov.pid).sum()
    jobs = (ov.jobs * share).groupby(ov.pid).sum()

    # Lots: whole lot to the catchment containing its center point.
    hit = gpd.sjoin(lots, ws, predicate="within")
    g = hit.groupby("pid")
    out = pd.DataFrame(index=pd.Index(ids, name="pid"))
    out["ex_population"] = people
    out["ex_jobs"] = jobs
    for col, src in FLOOR.items():
        out[col] = g[src].sum() * SQFT_TO_M2
    out["ex_res_units"] = g.unitsres.sum()
    out["ex_buildings"] = g.numbldgs.sum()
    out["ex_lots"] = g.size()
    out = out.fillna(0)
    out["ex_area_km2"] = area_km2
    land = out.ex_area_km2.where(out.ex_area_km2 > 0.01)
    out["ex_pop_density"] = out.ex_population / land
    out["ex_job_density"] = out.ex_jobs / land
    out["ex_floor_area_ratio"] = out.ex_floor_area_m2 / (land * 1e6)   # floor area per m² of catchment
    return out.round(3).reset_index()


def main():
    g = np.load(RAW / "walk_graph.npz")
    x, y, keep = g["x"], g["y"], g["in_main"]
    graph = csr_matrix((g["data"], g["indices"], g["indptr"]), shape=(len(x), len(x)))
    keep_ids = np.flatnonzero(keep)
    tree = cKDTree(np.column_stack([x[keep], y[keep]]))

    print("Loading Census blocks and LODES jobs...")
    blocks = load_blocks().merge(load_jobs(LODES_YEAR), on="geoid", how="left")
    blocks["jobs"] = blocks.jobs.fillna(0)
    blocks["block_m2"] = blocks.area
    blocks = blocks[blocks.block_m2 > 0]
    print(f"  {len(blocks):,} blocks, {blocks.population.sum():,.0f} people, {blocks.jobs.sum():,.0f} jobs")
    print("Loading PLUTO lots...")
    lots = load_lots().dropna(subset=["latitude", "longitude"])
    lots = gpd.GeoDataFrame(lots, geometry=gpd.points_from_xy(lots.longitude, lots.latitude), crs="EPSG:4326").to_crs(UTM)
    print(f"  {len(lots):,} lots, {lots.bldgarea.sum() * SQFT_TO_M2 / 1e6:,.0f} million m² of floor area")

    sc = pd.read_csv(DATA / "ridership" / "station_complexes.csv", comment="#", dtype={"station_complex_id": str})
    sc = sc[sc.transit_mode == "subway"]
    hexf = pd.read_csv(FEATURES / "hex_features.csv", comment="#")
    cand = pd.read_csv(MODEL / "candidates.csv", comment="#")[["hex_id"]].merge(
        hexf[["hex_id", "center_lon", "center_lat"]], on="hex_id")

    cols = {
        "ex_population": "residents within an 800 m walk (2020 Census blocks, split by block area inside)",
        "ex_jobs": f"jobs within an 800 m walk (LODES8 WAC {LODES_YEAR}, split by block area inside)",
        "ex_floor_area_m2": "building floor area of tax lots whose center is within the walk, m²",
        "ex_res_floor_m2": "residential floor area, m²", "ex_com_floor_m2": "commercial floor area, m²",
        "ex_office_floor_m2": "office floor area, m²", "ex_retail_floor_m2": "retail floor area, m²",
        "ex_industrial_floor_m2": "factory/industrial floor area, m²",
        "ex_res_units": "housing units", "ex_buildings": "buildings", "ex_lots": "tax lots",
        "ex_area_km2": "area of the 800 m walking catchment, km²",
        "ex_pop_density": "ex_population / ex_area_km2", "ex_job_density": "ex_jobs / ex_area_km2",
        "ex_floor_area_ratio": "ex_floor_area_m2 / catchment area (built floor per m² of catchment)",
    }
    sources = [("2020 Census blocks (TIGER/Line tabblock20, POP20)", TIGER_PAGE), ("LEHD LODES8 WAC", LODES_PAGE),
               ("NYC PLUTO tax lots", PLUTO_PAGE),
               ("Walk network: data/raw/walk_graph.npz (scripts/features_walk.py, OpenStreetMap)",
                "https://download.bbbike.org/osm/bbbike/NewYork/")]
    notes = ["Exact counterpart of the area-weighted ws_* columns in catchment_*.csv.",
             "A lot counts entirely in a catchment if its PLUTO center point is inside; very large lots (parks, "
             "airports, campuses) are therefore all-or-nothing."]
    for name, ids, lon, lat, key in [
            ("stations", sc.station_complex_id, sc.longitude, sc.latitude, "station_complex_id"),
            ("candidates", cand.hex_id, cand.center_lon, cand.center_lat, "hex_id")]:
        polys, _ = catchments(lon.values, lat.values, graph, x, y, tree, keep_ids)
        out = count(polys, ids.values, blocks, lots).rename(columns={"pid": key})
        print(f"  {name}: median {out.ex_population.median():,.0f} residents, {out.ex_jobs.median():,.0f} jobs "
              "within 800 m")
        write_features(out, "catchment_exact", f"Exact counts within an 800 m walk of each {name[:-1]}", sources,
                       {key: "station complex id" if key == "station_complex_id" else "hexagon id", **cols},
                       notes=notes, path=MODEL / f"catchment_exact_{name}.csv")


if __name__ == "__main__":
    main()

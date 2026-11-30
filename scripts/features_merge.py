"""Join every per-hexagon feature table into one file.

Takes the base grid attributes (borough, land area, stations, 2025 night light)
and every data/features/<name>.csv, joins them on hex_id, and writes
data/features/hex_features.csv (plain CSV: the header row, then one row per hexagon).

Run the individual scripts first (or after any of them changes):
    python scripts/features_neighborhoods.py
    python scripts/features_landuse.py
    python scripts/features_destinations.py
    python scripts/features_ntl_trend.py --project ml-ntl-dataset
    python scripts/features_proposals.py
    python scripts/features_walk.py
    python scripts/features_merge.py

Writes:  data/features/hex_features.csv
"""

import json

import pandas as pd

from features_common import FEATURES, HEXGRID, ROOT

OUT = FEATURES / "hex_features.csv"
BASE_COLUMNS = {
    "hex_id": "hexagon id (matches data/hexgrid.geojson)",
    "borough": "borough containing most of the hexagon",
    "center_lon": "hexagon center longitude (WGS84)",
    "center_lat": "hexagon center latitude (WGS84)",
    "land_km2": "land area of the hexagon after cutting to the shoreline, km²",
    "stations": "subway stations inside the hexagon (each station counted in one hexagon)",
    "nearest_station_m": "straight-line distance from the center to the nearest station center, m",
    "ntl_mean": "2025 mean night-time radiance on the hexagon's land, nW/cm²/sr (VIIRS annual V2.2)",
    "ntl_sum": "2025 sum of lights (radiance summed over pixels, weighted by share inside the hexagon)",
    "ntl_density": "ntl_sum / land_km2",
    "lit_pixels": "pixels with radiance > 1",
    "bright_pixels": "pixels with radiance > 50",
}


def main():
    grid = json.loads((HEXGRID).read_text())
    rows = []
    for f in grid["features"]:
        p = f["properties"]
        rows.append({k: p.get(k) for k in BASE_COLUMNS if k not in ("center_lon", "center_lat")}
                    | {"center_lon": p["center"][0], "center_lat": p["center"][1]})
    df = pd.DataFrame(rows)[list(BASE_COLUMNS)]

    tables = sorted(p for p in FEATURES.glob("*.csv") if p != OUT)
    for path in tables:
        table = pd.read_csv(path)
        assert len(table) == len(df) and table.hex_id.is_unique, f"{path.name}: expected one row per hexagon"
        clash = [c for c in table.columns if c != "hex_id" and c in df.columns]
        if clash:
            raise SystemExit(f"{path.name}: columns already present from another table: {clash}")
        df = df.merge(table, on="hex_id", how="left", validate="one_to_one")

    df.to_csv(OUT, index=False, lineterminator="\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(df)} rows, {len(df.columns)} columns from {len(tables)} tables")


if __name__ == "__main__":
    main()

"""Shared helpers for the per-hexagon feature scripts (scripts/features_*.py).

Every feature table is written to data/features/<name>.csv, one row per hexagon,
keyed by hex_id. The CSV holds only the data (a header row, then the rows); the title,
the data sources with links and what every column means are in data/features/<name>_info.txt.
Read with:

    pandas.read_csv("data/features/<name>.csv")
"""

import json
import os
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import geopandas as gpd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"          # large downloads, git-ignored
UTM = "EPSG:32618"          # UTM zone 18N, meters
USER_AGENT = "nyc-transit-gaps (NYU course project)"

# Grid size. By default everything uses the 500 m grid in data/ (hexgrid.geojson, features/, model/).
# For the hexagon-size experiment, NYC_GRID=r250 (or r500, r1000: circumradius in meters) sends the
# grid, its feature tables and its model tables to data/grids/<name>/ instead; scripts that don't
# depend on the grid (ridership, network.json, raw downloads) are unaffected.
GRID = os.environ.get("NYC_GRID", "").strip()
GRID_DIR = DATA / "grids" / GRID if GRID else DATA
GRID_RADIUS_M = int(GRID[1:]) if GRID.startswith("r") else 500
HEXGRID = GRID_DIR / "hexgrid.geojson"
FEATURES = GRID_DIR / "features"
MODEL_DIR = GRID_DIR / "model"


def load_hexes():
    """Hexagon grid (land-clipped polygons) as a GeoDataFrame in WGS84."""
    hexes = gpd.read_file(HEXGRID)
    center = hexes.pop("center").map(lambda c: json.loads(c) if isinstance(c, str) else c)
    hexes["center_lon"] = center.str[0]
    hexes["center_lat"] = center.str[1]
    return hexes[["hex_id", "borough", "center_lon", "center_lat", "land_km2", "geometry"]]


def hex_centers(hexes):
    """Hexagon centers as points, in the same row order as `hexes`."""
    return gpd.GeoDataFrame(
        hexes[["hex_id"]],
        geometry=gpd.points_from_xy(hexes.center_lon, hexes.center_lat),
        crs="EPSG:4326",
    )


def fetch(url, path=None, data=None):
    """Download `url` (POST if `data` is given). Cache to `path` if given."""
    if path and Path(path).exists():
        return Path(path).read_bytes()
    req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=600) as r:
        body = r.read()
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(body)
    return body


OVERPASS_SERVERS = [
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]


def overpass(query, cache):
    """Run an Overpass API query and return the parsed JSON (cached).

    Tries each public server in turn, since any one of them is often busy.
    """
    if (RAW / cache).exists():
        return json.loads((RAW / cache).read_bytes())
    data = ("data=" + urllib.parse.quote(query)).encode()
    for server in OVERPASS_SERVERS:
        try:
            req = urllib.request.Request(server, data=data, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            result = json.loads(body)
        except Exception as e:  # timeout, 429/504, or an HTML error page
            print(f"  overpass: {server} failed ({e}), trying next")
            continue
        RAW.mkdir(parents=True, exist_ok=True)
        (RAW / cache).write_bytes(body)
        return result
    raise RuntimeError("all Overpass servers failed")


def info_path(csv_path):
    """The text file that explains a CSV: data/x/<name>.csv -> data/x/<name>_info.txt."""
    csv_path = Path(csv_path)
    return csv_path.with_name(f"{csv_path.stem}_info.txt")


def read_info(csv_path):
    """Lines of a CSV's _info.txt (empty if it has none)."""
    p = info_path(csv_path)
    return p.read_text(encoding="utf-8").splitlines() if p.exists() else []


def write_features(df, name, title, sources, columns, notes=(), path=None, script=None):
    """Write `df` to data/features/<name>.csv (or `path`), data only, and its explanation
    (title, sources, column meanings, notes) to <name>_info.txt next to it.

    sources: list of (description, url)
    columns: dict of column name -> meaning (every column in df must be listed)
    notes:   extra lines (method, caveats)
    script:  script named in the header (default scripts/features_<name>.py)
    """
    missing = [c for c in df.columns if c not in columns]
    if missing:
        raise ValueError(f"columns without a description: {missing}")
    script = script or f"features_{name}.py"
    lines = [title, f"Built {date.today().isoformat()} by scripts/{script}", "", "Sources:"]
    lines += [f"  - {desc}: {url}" for desc, url in sources]
    lines += ["", "Columns:"]
    lines += [f"  {col}: {columns[col]}" for col in df.columns]
    if notes:
        lines += ["", "Notes:"] + [f"  {n}" for n in notes]

    path = Path(path) if path else FEATURES / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    info_path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.to_csv(path, index=False, lineterminator="\n")
    print(f"wrote {path.relative_to(ROOT)}: {len(df)} rows, {len(df.columns)} columns "
          f"(explained in {info_path(path).name})")

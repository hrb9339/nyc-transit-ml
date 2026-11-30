"""Where each station sits in the subway network.

The first models only describe the area around a station, and their biggest failure
is transfer hubs: stations served by 5+ lines are under-predicted about 3x (Times Sq,
Jackson Hts, ...), because they draw riders from the whole network. These features
describe the station's service and its reach:

  net_routes              routes serving the complex on weekdays, 6 am-9 pm
  net_stations            stations (GTFS parent stops) in the complex; 2+ = transfer complex
  net_transfer            1 if the complex joins 2+ stations
  net_peak_trains_hr      weekday trains stopping per hour, 7-10 am, both directions
  net_daily_trains        weekday trains stopping, whole day
  net_reach_30min         station complexes reachable within a 30-minute scheduled ride
                          (transfers between platforms within 300 m cost walk + 3 min)
  net_jobs_30min          jobs within 800 m of those complexes (catchment jobs, summed):
                          an access-to-opportunities measure

Candidates (hexagons without a station) have no service yet, so it is assumed, in two
scenarios that bracket the answer:
  local (default)  one route, not a transfer, the median peak / daily trains of one-route
                   stations; reach and jobs from the nearest station complex with the
                   extra ride there (straight line at 30 km/h) taken off the 30 minutes
  extend           the nearest complex's routes and trains (as if its line were extended),
                   still a single station, same reach rule
The extend values are written with a `__extend` suffix; the model uses the local ones
unless a scenario is chosen explicitly.

Writes:  data/model/network_stations.csv     one row per station complex
         data/model/network_candidates.csv   one row per candidate hexagon (both scenarios)
Usage:   python scripts/features_network.py   (after build_training_table.py, features_catchment.py)
"""

import io
import zipfile

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from features_common import DATA, FEATURES, MODEL_DIR, RAW, fetch, write_features
from features_midtown import subway_graph

GTFS_URL = "https://rrgtfsfeeds.s3.amazonaws.com/gtfs_subway.zip"
GTFS_PAGE = "https://new.mta.info/developers"
STATIONS_URL = "https://data.ny.gov/resource/39hk-dx4f.csv?$limit=5000"
STATIONS_PAGE = "https://data.ny.gov/Transportation/MTA-Subway-Stations/39hk-dx4f"
MODEL = MODEL_DIR
REACH_MIN = 30
CANDIDATE_SPEED_KM_PER_MIN = 0.5   # 30 km/h: extra ride from the nearest station to a new one
to_utm = Transformer.from_crs("EPSG:4326", "EPSG:32618", always_xy=True).transform


def hours(hms):
    h, m, s = map(int, hms.split(":"))
    return h + m / 60 + s / 3600


def service(zf):
    """Weekday stop events per parent stop: peak trains/hour, daily trains, daytime routes."""
    read = lambda name: pd.read_csv(zf.open(name), dtype=str)
    cal = read("calendar.txt")
    weekday = set(cal[(cal.monday == "1") & (cal.tuesday == "1") & (cal.wednesday == "1")].service_id)
    trips = read("trips.txt")
    trips = trips[trips.service_id.isin(weekday)][["trip_id", "route_id"]]
    st = read("stop_times.txt")[["trip_id", "stop_id", "departure_time"]].merge(trips, on="trip_id")
    st["parent"] = st.stop_id.str.replace(r"[NS]$", "", regex=True)
    st["h"] = st.departure_time.map(hours) % 24
    peak = st[(st.h >= 7) & (st.h < 10)].groupby("parent").size() / 3
    daily = st.groupby("parent").size()
    day = st[(st.h >= 6) & (st.h < 21)]
    routes = day.groupby("parent").route_id.agg(lambda r: set(r.str.replace("X$", "", regex=True)))
    return pd.DataFrame({"peak": peak, "daily": daily, "routes": routes}).fillna({"peak": 0, "daily": 0})


def main():
    zf = zipfile.ZipFile(io.BytesIO(fetch(GTFS_URL, RAW / "gtfs_subway.zip")))
    svc = service(zf)
    stations = pd.read_csv(io.BytesIO(fetch(STATIONS_URL, RAW / "mta_subway_stations.csv")),
                           dtype={"gtfs_stop_id": str, "complex_id": str})
    stations = stations[["gtfs_stop_id", "complex_id", "stop_name"]].join(svc, on="gtfs_stop_id")
    missing = stations.daily.isna().sum()
    if missing:
        print(f"  {missing} stations with no weekday service in the GTFS feed (counted as 0)")

    sc = pd.read_csv(DATA / "ridership" / "station_complexes.csv", comment="#", dtype={"station_complex_id": str})
    sc = sc[sc.transit_mode == "subway"]
    ws = pd.read_csv(MODEL / "catchment_stations.csv", comment="#", dtype={"station_complex_id": str})
    jobs = ws.set_index("station_complex_id").ws_jobs

    # ---- per complex: service
    g = stations.groupby("complex_id")
    cx = pd.DataFrame({
        "net_routes": g.routes.agg(lambda s: len(set().union(*[r for r in s if isinstance(r, set)]))),
        "net_stations": g.size(),
        "net_peak_trains_hr": g.peak.sum().round(1),
        "net_daily_trains": g.daily.sum(),
    })
    cx["net_transfer"] = (cx.net_stations > 1).astype(int)

    # ---- per complex: reach within 30 minutes (min over the complex's platforms)
    ids, idx, lon, lat, x, y, names, graph = subway_graph()
    stop_complex = dict(zip(stations.gtfs_stop_id, stations.complex_id))
    node_complex = np.array([stop_complex.get(s) for s in ids], dtype=object)
    minutes = dijkstra(graph, directed=True)   # node x node scheduled minutes
    complexes = sorted(set(c for c in node_complex if c))
    cidx = {c: i for i, c in enumerate(complexes)}
    # complex x complex minutes: min over platforms on both sides
    by_node = pd.DataFrame(minutes, index=node_complex, columns=node_complex)
    by_node = by_node.loc[by_node.index.notna(), by_node.columns.notna()]
    cmin = by_node.groupby(level=0).min().T.groupby(level=0).min().T.reindex(index=complexes, columns=complexes)
    cm = cmin.to_numpy()
    job_vec = jobs.reindex(complexes).fillna(0).to_numpy()

    def reach(rows, budget):
        """complexes and jobs reachable from complex rows within per-row minute budgets."""
        ok = cm[rows] <= np.asarray(budget)[:, None]
        return ok.sum(axis=1), (ok * job_vec).sum(axis=1)

    rows = np.array([cidx[c] for c in cx.index if c in cidx])
    n, j = reach(rows, np.full(len(rows), REACH_MIN))
    cx.loc[[c for c in cx.index if c in cidx], "net_reach_30min"] = n
    cx.loc[[c for c in cx.index if c in cidx], "net_jobs_30min"] = np.round(j)

    st = sc[["station_complex_id"]].join(cx, on="station_complex_id")
    lost = st.net_routes.isna().sum()
    if lost:
        print(f"  {lost} ridership complexes not found in the MTA station list: "
              f"{sc.station_complex_id[st.net_routes.isna()].tolist()}")
    feats = ["net_routes", "net_stations", "net_transfer", "net_peak_trains_hr", "net_daily_trains",
             "net_reach_30min", "net_jobs_30min"]
    st = st[["station_complex_id", *feats]]

    # ---- candidates: two service scenarios, reach from the nearest station complex
    hexf = pd.read_csv(FEATURES / "hex_features.csv", comment="#")
    cand = pd.read_csv(MODEL / "candidates.csv", comment="#")[["hex_id"]].merge(
        hexf[["hex_id", "center_lon", "center_lat"]], on="hex_id")
    sx, sy = to_utm(sc.longitude.values, sc.latitude.values)
    cxx, cyy = to_utm(cand.center_lon.values, cand.center_lat.values)
    dist, near = cKDTree(np.column_stack([sx, sy])).query(np.column_stack([cxx, cyy]))
    near_id = sc.station_complex_id.values[near]
    extra = dist / 1000 / CANDIDATE_SPEED_KM_PER_MIN
    near_rows = np.array([cidx.get(c, -1) for c in near_id])
    valid = near_rows >= 0
    n, j = np.zeros(len(cand)), np.zeros(len(cand))
    n[valid], j[valid] = reach(near_rows[valid], np.clip(REACH_MIN - extra[valid], 0, None))

    one = st[(st.net_routes == 1) & (st.net_transfer == 0)]
    near_svc = cx.reindex(near_id)
    out = pd.DataFrame({"hex_id": cand.hex_id, "nearest_complex_id": near_id, "nearest_complex_m": np.round(dist)})
    out["net_routes"] = 1
    out["net_stations"] = 1
    out["net_transfer"] = 0
    out["net_peak_trains_hr"] = one.net_peak_trains_hr.median()
    out["net_daily_trains"] = one.net_daily_trains.median()
    out["net_reach_30min"] = n
    out["net_jobs_30min"] = np.round(j)
    out["net_routes__extend"] = near_svc.net_routes.values
    out["net_peak_trains_hr__extend"] = near_svc.net_peak_trains_hr.values
    out["net_daily_trains__extend"] = near_svc.net_daily_trains.values

    desc = {
        "net_routes": "routes serving the complex on weekdays 6 am-9 pm (GTFS)",
        "net_stations": "stations (GTFS parent stops) in the complex",
        "net_transfer": "1 if the complex joins 2+ stations",
        "net_peak_trains_hr": "weekday trains stopping per hour 7-10 am, both directions, all platforms",
        "net_daily_trains": "weekday trains stopping, whole day, all platforms",
        "net_reach_30min": f"station complexes reachable within a {REACH_MIN}-minute scheduled ride "
                           "(transfers within 300 m: walk + 3 min)",
        "net_jobs_30min": f"jobs within 800 m of the complexes reachable within {REACH_MIN} minutes (summed)",
    }
    sources = [("MTA subway GTFS (weekday schedule)", GTFS_PAGE),
               ("MTA Subway Stations (GTFS stop -> station complex)", STATIONS_PAGE),
               ("Subway travel-time graph: data/network.json via features_midtown.subway_graph", "data/network.json"),
               ("Catchment jobs: data/model/catchment_stations.csv", "data/model/catchment_stations.csv")]
    write_features(st, "network", "Subway network position of each station complex", sources,
                   {"station_complex_id": "MTA station complex id", **desc},
                   notes=["Reach counts include the complex itself.",
                          "Overlapping catchments are counted once per reachable complex (an index, not a "
                          "head count)."],
                   path=MODEL / "network_stations.csv")
    write_features(out, "network", "Assumed subway service for a new station at each candidate hexagon",
                   sources,
                   {"hex_id": "hexagon id", "nearest_complex_id": "nearest existing station complex",
                    "nearest_complex_m": "straight-line distance to it, m",
                    **{k: f"[scenario local] {v}" for k, v in desc.items()},
                    "net_routes__extend": "[scenario extend] routes of the nearest complex",
                    "net_peak_trains_hr__extend": "[scenario extend] peak trains/hour of the nearest complex",
                    "net_daily_trains__extend": "[scenario extend] daily trains of the nearest complex"},
                   notes=["Scenario local: one route, not a transfer, median service of one-route stations.",
                          "Scenario extend: the nearest complex's routes and trains, still not a transfer.",
                          f"Both: reach and jobs from the nearest complex within {REACH_MIN} minutes minus the "
                          "extra ride to the new station (straight line at 30 km/h)."],
                   path=MODEL / "network_candidates.csv")
    print(st.describe().loc[["mean", "50%", "max"]].round(1).to_string())
    print(st.merge(sc[["station_complex_id", "station_complex"]]).nlargest(5, "net_jobs_30min")
          [["station_complex", "net_routes", "net_peak_trains_hr", "net_reach_30min", "net_jobs_30min"]].to_string())


if __name__ == "__main__":
    main()

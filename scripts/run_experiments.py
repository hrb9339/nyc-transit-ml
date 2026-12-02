"""Reproduce the main experiments, start to finish, from the data committed in the repo."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from features_common import RAW, fetch

HERE = Path(__file__).resolve().parent
PBF_URL = "https://download.bbbike.org/osm/bbbike/NewYork/NewYork.osm.pbf"


def run(script, *args):
    t = time.time()
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(HERE / script), *args], check=True, cwd=HERE.parent)
    print(f"=== {script}: {time.time() - t:.0f} s", flush=True)


def run_notebook(path):
    """Execute a notebook top to bottom and save it with its new outputs."""
    t = time.time()
    print(f"\n=== {path}", flush=True)
    nb = HERE.parent / path
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3", str(nb)],
                   check=True, cwd=nb.parent)
    print(f"=== {path}: {time.time() - t:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-features", action="store_true", help="reuse the committed catchment/network tables")
    args = ap.parse_args()

    if not args.skip_features:
        if not (RAW / "walk_graph.npz").exists():
            if not (RAW / "NewYork.osm.pbf").exists():
                print("downloading the NYC OpenStreetMap extract (~150 MB)...", flush=True)
                fetch(PBF_URL, RAW / "NewYork.osm.pbf")
            run("features_walk.py")
            # features_walk.py also rewrites data/features/walk.csv from the newest extract
            subprocess.run(["git", "checkout", "--", "data/features/walk.csv"], cwd=HERE.parent, check=False)
        run("features_catchment.py")
        run("features_network.py")
        run("features_catchment_exact.py")
    run_notebook("notebooks/02_ridership_model.ipynb")
    if not (RAW / "walk_graph.npz").exists():
        sys.exit("gap_score.py needs data/raw/walk_graph.npz: run without --skip-features once")
    run("gap_score.py")
    run("analysis_rigor.py")
    run("validate_external.py")
    run("uncertainty_qrf.py")
    run("make_figures.py")
    run("make_results.py")
    print("\ndone: see results.csv, and data/model/results/summary.md, gap_summary.md, rigor_summary.md, "
          "external_summary.md and uncertainty_summary.md")


if __name__ == "__main__":
    main()

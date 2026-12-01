# NYC Transit Gaps: where would a new subway station be used?

A machine-learning model of New York City subway ridership, used to rank places that have no station yet.

The city is split into 1,402 hexagons (about 0.65 km² each). The model learns weekday ridership at the **424 existing station complexes** from what surrounds them: people, jobs and floor area within an 800 m walk, land use, income, buses and other rail, night-time lights, and position in the subway network. It then predicts ridership, with a 90% range, for the hexagons that have no station, and recommends the sites that stay near the top even at the low end of their range.

NYU Machine Learning final project.

## Results

The two main results are in **`results.csv`** (filter on the `table` column):

- `model_comparison`: 27 models (5 model types × different feature sets), all scored on neighborhoods they never saw.
- `site_prediction`: every candidate site, with predicted riders, its 90% range, new riders, ranks and the final verdict.

| Finding | Number |
|---|---|
| Best model on existing stations (direct ridership model, uses service level) | R² 0.74 (log ridership, held-out neighborhoods) |
| Model used to score new sites (random forest + ridge, no service level) | R² 0.65; 0.55 on whole held-out boroughs |
| Back-test: Second Avenue Subway (2017) / Hudson Yards (2015), predicted as if new | −15% / −25% (the 0.74 model misses Second Avenue by 66%) |
| How unlike existing stations the candidate sites are | a classifier tells them apart with AUC 0.97 |
| 90% ranges: conformal scaled by novelty vs Quantile Regression Forest | 94% vs 86% coverage on the most novel stations |
| Top 20 sites within 800 m of a planned line (Interborough Express, Second Ave Phase 2, Utica Ave) | 3.1× the share expected by chance (p = 0.016) |
| Final ranking | 12 recommended sites, led by Corona, Old Astoria-Hallets Point and Jackson Heights; 8 promising but too uncertain |

**Why not the best model?** It relies on service level (trains per hour, routes), but the MTA runs more trains where there are more riders, and a new station has no service level yet. Models that use it explain existing stations well but badly under-predict real new stations, so new sites are scored with the best model that doesn't use it.

Details: `data/model/results/` (`summary.md` for the models and back-tests, `uncertainty_summary.md` and `uncertainty_intervals.csv` for the ranges, `final_ranking.csv` for the final ranking, `gap_summary.md` for new riders and need, `rigor_summary.md` for how unlike the stations the candidates are, `external_summary.md` for the planned lines and the MTA's forecasts) and four figures in `data/model/results/figures/`: the model comparison (`fig_model_ladder`), the back-tests (`fig_backtests`), and the need and opportunity maps (`fig_need_maps`, `fig_opportunity_map`).

## How it works

1. **Data** (`scripts/build_*.py`, `scripts/features_*.py`, `scripts/gee_ntl.py`): download public data (Census, LODES jobs, PLUTO tax lots, MTA GTFS and ridership, OpenStreetMap, VIIRS night lights) and turn it into one row of features per hexagon.
2. **Training table** (`scripts/features_merge.py`, `scripts/build_training_table.py`, `scripts/features_catchment*.py`, `scripts/features_network.py`): one row per station complex (with its ridership, the target) and one per candidate site.
3. **Models** (`notebooks/02_ridership_model.ipynb`, with its building blocks in `scripts/modeling.py`): every model is trained and scored with the same protocol. Whole neighborhoods are held out (5 folds by neighborhood, 3 shuffles), because neighboring stations would leak the answer. A tougher test holds out whole boroughs.
4. **Scoring sites** (`scripts/gap_score.py`): predicted riders for each candidate, new riders (the share of its walk area not already near rail) and need (people far from a station).
5. **Can we trust it?** (`scripts/analysis_rigor.py`, `scripts/validate_external.py`): how unlike the training stations the candidates are (a classifier tells them apart with AUC 0.97), each candidate's novelty, a flag for sites beyond the training range, a 90% range of predicted riders that widens with novelty, and agreement with the MTA's planned lines.
6. **Ranges and final ranking** (`scripts/uncertainty_qrf.py`): five ways to build a 90% range compared on the same folds; the most honest one decides which sites are recommended.
7. **Outputs** (`scripts/make_figures.py`, `scripts/make_results.py`): figures and `results.csv`.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_experiments.py
```

This rebuilds the walk-area and network features, runs every model and check, and writes `results.csv` (15-35 minutes on a laptop). The first run downloads about 450 MB of raw data into `data/raw/` (git-ignored). To only rebuild `results.csv` from the committed results: `python scripts/make_results.py`.

The per-hexagon feature tables (`data/features/`) and the training tables (`data/model/`) are committed, so the models run without rebuilding them. Rebuilding them from scratch uses the `features_*.py` scripts; the night-light features need a Google Earth Engine account (`scripts/gee_ntl.py`, `scripts/features_ntl_trend.py`).

**The model is `notebooks/02_ridership_model.ipynb`**: it trains and compares the 27 models, back-tests them, picks the scoring model, predicts every candidate site and saves the results the next steps use (`cv_metrics.csv`, `backtests.csv`, `candidate_predictions.csv`, `summary.md`). Every step's output is saved in the notebook, including the model-comparison and back-test figures, so it can be read on GitHub without running it. Its building blocks (data loading, model types, testing protocol, the list of 27 models) are also in `scripts/modeling.py`, which the other scripts import. Rerunning it takes about 15 minutes; the seed is fixed, so the numbers come out the same.

`notebooks/01_baseline_random_forest.ipynb` is the first stage of the modeling: baselines, a first random forest, tree settings, feature-group ablation and failure analysis, before the network features were added.

## Team

Hriday, Aviral and Khushi (NYU Machine Learning).

# External checks (2026-11-29)

## A. Do our top sites sit near the planned lines?

Share of hexagons whose center is within 800 m of the Interborough Express, Second Avenue Subway Phase 2 or Utica Avenue alignments, against the share expected if the same number were drawn at random from the same pool (20,000 draws; candidate sets from eligible candidates, need sets from all hexagons).

| set                              |   share_within_800m |   chance_share |   ratio_to_chance |   p_value |
|:---------------------------------|--------------------:|---------------:|------------------:|----------:|
| top 10 sites by new riders       |                0.3  |          0.08  |             3.738 |     0.038 |
| top 20 sites by new riders       |                0.25 |          0.08  |             3.106 |     0.016 |
| top 50 sites by new riders       |                0.2  |          0.081 |             2.483 |     0.004 |
| 10 stations picked one at a time |                0.2  |          0.081 |             2.472 |     0.193 |
| top 50 hexagons by night need    |                0.14 |          0.057 |             2.46  |     0.018 |
| top 50 hexagons by day need      |                0.06 |          0.057 |             1.053 |     0.549 |

By line: `external_planned_lines.csv`.

## B. How do we rate the MTA's own expansion candidates?

MTA 2025-2044 20-Year Needs Assessment, Comparative Evaluation (2045 forecasts, parsed from the PDF). Project area = hexagons within 800 m of the project's stations or alignment (OpenStreetMap). Percentiles: need among all hexagons, opportunity among eligible candidates (1 = highest).

| project                                                   |   new_daily_riders_2045 |   share_riders_equity_areas |   hexagons |   share_with_station_already |   need_night_pctile |   need_day_pctile |   our_opportunity_pctile |   our_best_new_riders |   in_our_top50 |
|:----------------------------------------------------------|------------------------:|----------------------------:|-----------:|-----------------------------:|--------------------:|------------------:|-------------------------:|----------------------:|---------------:|
| Interborough Express                                      |                   13200 |                       0.947 |         56 |                        0.464 |               0.581 |             0.547 |                    0.507 |                  5781 |              3 |
| Second Avenue Subway South to Houston                     |                    2900 |                       0.597 |         13 |                        0.692 |               0.434 |             0.423 |                    0.812 |                  7437 |              2 |
| Second Avenue Subway West Extension 125th Street/Broadway |                    7500 |                       0.935 |          7 |                        0.857 |               0.147 |             0.113 |                    0.011 |                     0 |              0 |
| Tenth Av Station on the 7 Line                            |                     600 |                       0.488 |          3 |                        1     |               0.367 |             0.369 |                  nan     |                   nan |              0 |
| New Lots Avenue 3 Line Extension Flatlands                |                     300 |                       0.99  |          3 |                        0     |               0.674 |             0.735 |                    0.8   |                  3785 |              0 |
| Utica Alt B: Subway to Kings Plaza                        |                    2900 |                       0.864 |         19 |                        0.053 |               0.879 |             0.832 |                    0.812 |                  9920 |             10 |
| Rockaway Beach Branch Reactivation New York City Transit  |                    2000 |                       0.84  |         18 |                        0.389 |               0.461 |             0.467 |                    0.484 |                  5258 |              1 |
| Hudson Line to Penn Station                               |                    1900 |                       0.781 |          3 |                        1     |               0.123 |             0.097 |                  nan     |                   nan |              0 |
| W to Red Hook                                             |                     100 |                       0.229 |          3 |                        0     |               0.469 |             0.533 |                    0.835 |                  4097 |              1 |

Agreement across projects (Spearman; few projects, so read as descriptive):

| comparison                                                         |   spearman |   p_value |   projects |
|:-------------------------------------------------------------------|-----------:|----------:|-----------:|
| MTA new daily riders vs our opportunity percentile                 |     -0.523 |     0.229 |          7 |
| MTA share of riders from equity areas vs our night need percentile |      0.4   |     0.286 |          9 |
| MTA share of riders from equity areas vs our day need percentile   |      0.4   |     0.286 |          9 |

Skipped: Lower Montauk Branch Reactivation (alignment not identifiable in OpenStreetMap (mapped as freight tracks)); Elmhurst Station (LIRR) (location given only as the former Elmhurst station); Sunnyside Station (LIRR) (location given only as the Sunnyside/Long Island City area); Staten Island North Shore Bus Rapid Transit (Staten Island: no training stations, so no opportunity score); Staten Island West Shore Bus Rapid Transit (Staten Island: no training stations, so no opportunity score); Utica Alt A: BRT (Kings Plaza to Woodhull Hospital) (bus rapid transit, no stations (Alt B covers the corridor)); Utica Alt C: Subway to Church Avenue and BRT (same corridor as Alt B); Ridgewood Busway (busway, no new access); Utica Nostrand Junction Capacity Improvements (capacity, no new access).

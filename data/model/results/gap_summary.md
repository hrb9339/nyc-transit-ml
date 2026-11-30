# Transit gaps (2026-11-29)

Need = people more than a comfortable walk from the subway (0 within 400 m, full at 1200 m+), per km²; night = residents, day = workers + students + 0.5 x residents. Opportunity = new riders a station would add (avg_access_exact, one model per time window).

## Time-window models (held-out scores)

| window     |   share_of_weekday_entries |   r2_neighborhoods |   r2_boroughs |   spearman |   median_abs_pct_err |
|:-----------|---------------------------:|-------------------:|--------------:|-----------:|---------------------:|
| daily_2025 |                    nan     |              0.647 |         0.553 |      0.794 |               31.226 |
| am_peak    |                      0.26  |              0.375 |         0.209 |      0.621 |               34.206 |
| midday     |                      0.29  |              0.669 |         0.582 |      0.813 |               33.146 |
| pm_peak    |                      0.306 |              0.773 |         0.723 |      0.876 |               33.574 |
| night      |                      0.144 |              0.612 |         0.549 |      0.77  |               36.133 |
| day        |                      0.856 |              0.655 |         0.558 |      0.803 |               31.79  |

The daily_2025 target is the 2025 mean; the windows use the last 6 months of hourly data (data/ridership/station_hourly.csv).

## Highest need (underserved people)

Night (residents):

| hex_id   | borough   |   population |   walk_to_entrance_m |   underserved_night |   gap_need_night |
|:---------|:----------|-------------:|---------------------:|--------------------:|-----------------:|
| r051c034 | Bronx     |        23050 |                 1282 |               23050 |            35462 |
| r054c036 | Bronx     |        21259 |                 1408 |               21259 |            32706 |
| r039c042 | Queens    |        20905 |                 1292 |               20905 |            32162 |
| r037c038 | Queens    |        25132 |                 1054 |               20558 |            31628 |
| r037c039 | Queens    |        18656 |                 1523 |               18656 |            28702 |
| r040c043 | Queens    |        17201 |                 1218 |               17201 |            26463 |
| r041c042 | Queens    |        20490 |                 1049 |               16617 |            25565 |
| r057c041 | Bronx     |        16308 |                 1448 |               16308 |            25089 |
| r050c034 | Bronx     |        16273 |                 1230 |               16273 |            25035 |
| r040c037 | Queens    |        16252 |                 1214 |               16252 |            25003 |

Day (workers + students + a x residents):

| hex_id   | borough   |   jobs |   students |   walk_to_entrance_m |   underserved_day |   gap_need_day |
|:---------|:----------|-------:|-----------:|---------------------:|------------------:|---------------:|
| r037c042 | Queens    |   1298 |      20691 |                 2594 |             23922 |          36803 |
| r037c027 | Manhattan |  37134 |        995 |                  774 |             23627 |          38231 |
| r035c045 | Queens    |   2014 |      18767 |                 1778 |             22579 |          34737 |
| r055c036 | Bronx     |   3898 |      15630 |                 1447 |             21672 |          33342 |
| r051c034 | Bronx     |   4330 |       4994 |                 1282 |             20849 |          32075 |
| r037c038 | Queens    |   5902 |       4444 |                 1054 |             18742 |          28834 |
| r038c028 | Manhattan |  20604 |        512 |                  805 |             16697 |          35004 |
| r054c036 | Bronx     |   4636 |       1172 |                 1408 |             16438 |          25289 |
| r039c042 | Queens    |   2180 |       3750 |                 1292 |             16382 |          25203 |
| r050c034 | Bronx     |   3166 |       4522 |                 1230 |             15824 |          24345 |

## Highest opportunity by window (eligible candidates)

Top 20 sites shared between the night and day windows: **15 of 20**.

|    | daily_2025   | am_peak   | midday   | pm_peak   | night    | day      |
|---:|:-------------|:----------|:---------|:----------|:---------|:---------|
|  0 | r018c033     | r037c039  | r041c025 | r041c025  | r018c033 | r056c042 |
|  1 | r056c042     | r040c037  | r018c033 | r037c027  | r024c038 | r018c033 |
|  2 | r037c039     | r056c042  | r056c042 | r042c026  | r041c025 | r041c025 |
|  3 | r041c025     | r018c033  | r037c027 | r038c028  | r056c042 | r037c039 |
|  4 | r037c027     | r024c033  | r037c039 | r038c024  | r037c027 | r037c027 |
|  5 | r024c038     | r024c032  | r041c036 | r018c033  | r041c036 | r024c038 |
|  6 | r041c036     | r039c042  | r024c038 | r041c030  | r037c039 | r040c037 |
|  7 | r040c037     | r040c038  | r042c026 | r028c024  | r019c032 | r024c033 |
|  8 | r024c033     | r042c032  | r039c042 | r056c042  | r048c037 | r042c032 |
|  9 | r024c032     | r040c036  | r042c032 | r039c028  | r024c033 | r041c036 |

## Stations picked one at a time (daily, avg_access_exact)

Each pick counts its 800 m walk area as served and becomes competition for its neighbours, so later picks are spread out instead of clustering.

|   pick | hex_id   | borough   | ntaname                             |   new_riders_when_picked |   new_riders_alone |
|-------:|:---------|:----------|:------------------------------------|-------------------------:|-------------------:|
|      1 | r018c033 | Brooklyn  | Marine Park-Mill Basin-Bergen Beach |                     9920 |               9920 |
|      2 | r056c042 | Bronx     | Co-op City                          |                     9753 |               9753 |
|      3 | r037c039 | Queens    | Corona                              |                     7902 |               7902 |
|      4 | r041c025 | Manhattan | Hell's Kitchen                      |                     7460 |               7460 |
|      5 | r037c027 | Manhattan | Murray Hill-Kips Bay                |                     7437 |               7437 |
|      6 | r024c038 | Brooklyn  | Spring Creek-Starrett City          |                     7073 |               7073 |
|      7 | r041c036 | Queens    | East Elmhurst                       |                     6336 |               6336 |
|      8 | r024c033 | Brooklyn  | East Flatbush-Rugby                 |                     5781 |               5781 |
|      9 | r039c042 | Queens    | Flushing-Willets Point              |                     5502 |               5502 |
|     10 | r042c032 | Queens    | Old Astoria-Hallets Point           |                     5494 |               5494 |

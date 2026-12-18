[![tests](https://github.com/tisyavaidya/ul-delays/actions/workflows/tests.yml/badge.svg)](https://github.com/tisyavaidya/ul-delays/actions/workflows/tests.yml)

# 🚌 Is UL late?

**How punctual are Uppsala's buses, and what makes them late?**

An end-to-end data science project on **4.8 million real bus departures** in Uppsala County: raw GTFS-Realtime archives from Trafiklab, joined with hourly SMHI weather, cleaned, analysed and served as an interactive Streamlit dashboard.

📓 **Full walkthrough: [`notebooks/ul_delays.ipynb`](notebooks/ul_delays.ipynb)**. It covers the raw feed, how predictions become observations, data cleaning, punctuality, routes, weather with a day-level bootstrap, and a stop map, with all outputs included.

![Dashboard](reports/figures/dashboard.png)

## Key findings

Data: **4,800,379 stop events** on 21,572 trips across **228 UL bus lines**, 1 November – 14 December 2026 (43 complete service days).
A departure counts as *on time* if it leaves no more than 1 min early and no more than 3 min late.

| | |
|---|---|
| On time | **61.4%** of departures (31.6% late, 6.9% early) |
| Typical delay | median **1.7 min**, 90th percentile **6.5 min** |
| Rush hour | on weekdays, **46%** of departures between 15:00 and 18:00 are late, against **26%** between 10:00 and 14:00. The worst hour is 16:00, at 50%. |
| City vs regional | city lines are **71%** on time; regional lines only **57%** |
| Snow | hours with snowfall have **+8.0 percentage points** more late departures (95% CI +3.8 to +12.3) |
| Rain | no clear effect: +2.9 pp, but the 95% CI (−1.7 to +7.3) includes zero |
| Along the route | delay grows from 1.5 min at the first stops to 2.9 min at 70–80% of the way, then drops to 1.9 min near the end. That pattern fits recovery time built into the timetable. |

Full tables: [`reports/findings.md`](reports/findings.md)

<p>
<img src="reports/figures/late_by_hour.png" width="49%">
<img src="reports/figures/delay_propagation.png" width="49%">
<img src="reports/figures/late_by_temperature.png" width="49%">
<img src="reports/figures/delay_distribution.png" width="49%">
</p>

## How it works

```
Trafiklab KoDa  ──►  ~6,000 GTFS-RT snapshots/day  ──►  one row per stop event  ──┐
(UL TripUpdates)      (protobuf, every ~15 s)            (parse.py)                │
                                                                                   ├─►  analysis + dashboard
Trafiklab KoDa  ──►  weekly static GTFS  ──►  line & stop names, vehicle type  ────┤
SMHI Open Data  ──►  hourly temp / wind / precipitation (Uppsala Aut)  ────────────┘
```

1. **Download** (`koda.py`, `smhi.py`). KoDa builds archives on demand, so the client polls on HTTP 202 and backs off on 429/503. Weather comes from the closest active SMHI station: the CSV-only quality-controlled archive combined with the latest-months JSON.
2. **From predictions to observations** (`parse.py`). The real-time feed contains *predicted* delays for upcoming stops, refreshed every ~15 s. For each (trip, service date, stop) I keep the **last prediction made before the bus reached the stop** (with a 60 s grace for feed lag). At that point the prediction is effectively the observed delay. The reduction streams through the snapshots, so a full day (~6,000 snapshots) never sits in memory at once.
3. **Enrich and clean** (`build.py`). Trips are joined to weekly timetables, because timetables change mid-season. Events are grouped by the trip's *service date*, so a trip that runs past midnight still counts for the day it started. The cleaning step drops non-bus services, trips with no timetable match, and events whose last prediction was made more than 30 min before the event. Every removal is counted in `clean_report.json`.
4. **City vs regional** is decided from the data rather than hard-coded line numbers: a line is a *city* line if at least 90% of its stop events are within 7 km of Uppsala Central.
5. **Statistics** (`analysis.py`). Weather effects use a **bootstrap that resamples whole days**. Departures on the same day share weather and traffic, so resampling individual departures would give falsely narrow confidence intervals.

## Data quality notes

- **KoDa file names are in local time** despite their "Z" (UTC) suffix. The pipeline uses only the timestamps inside the messages, so the analysis is unaffected.
- **6 Nov 2026 is missing.** Trafiklab's archive for that day is corrupt (invalid 7z header, also after re-downloading), so the day is excluded.
- **Mid-December timetable change.** In the last days of the period, trip counts jump: on Monday 14 Dec, city lines 1 and 5–10 run 70–150 more trips than on the Monday before, and some regional lines appear or disappear. This is in the timetable itself, not a data error.
- 2.5% of stop events had no timetable match and 0.8% had stale predictions. Both are dropped and counted.
- Weather comes from a single station (Uppsala Aut), so it describes conditions in the city better than at the far ends of regional lines.
- This analysis is observational: snowy days also differ in other ways (e.g. darkness, travel patterns), so the snow effect is an association, not a proven cause.

## Run it yourself

```bash
pip install -r requirements.txt
cp .env.example .env          # add a free KoDa key from trafiklab.se

python scripts/pipeline.py all --start 2026-11-01 --end 2026-12-14   # download → parse → build → report
jupyter lab notebooks/ul_delays.ipynb   # the analysis walkthrough
streamlit run app/streamlit_app.py
pytest
```

The dashboard runs on the small aggregates in `app/`, so it works without downloading the raw data (~700 MB).

## Project structure

```
src/uldelays/
  koda.py        KoDa API client (polling, retries, backoff)
  smhi.py        SMHI weather client + nearest-station lookup
  parse.py       GTFS-RT snapshots → observed stop events
  static.py      static GTFS: lines, stops, vehicle types
  build.py       joins, service dates, cleaning, city/regional labels
  analysis.py    punctuality tables, day-level bootstrap, figures
notebooks/            step-by-step analysis (start here)
scripts/pipeline.py   CLI for the whole pipeline
app/streamlit_app.py  interactive dashboard
tests/                unit tests on hand-built GTFS-RT feeds
reports/              findings and figures
```

## Data sources

- [Trafiklab – KoDa](https://www.trafiklab.se/api/trafiklab-apis/koda/), historical GTFS and GTFS-Realtime for UL (Upplands Lokaltrafik)
- [SMHI Open Data – meteorological observations](https://opendata.smhi.se/), station 97510 Uppsala Aut



[![tests](https://github.com/tisyavaidya/ul-delays/actions/workflows/tests.yml/badge.svg)](https://github.com/tisyavaidya/ul-delays/actions/workflows/tests.yml)

# 🚌 Is UL late?

**How punctual are Uppsala's buses, and what makes them late?**

An end-to-end data science project on **12.8 million real bus departures** in Uppsala County, in summer and late autumn 2026. It goes from raw GTFS-Realtime archives (Trafiklab) and hourly SMHI weather to cleaned data, a regression model that separates darkness, snow, season and rush hour, and an interactive Streamlit dashboard.

📓 **Full walkthrough: [`notebooks/ul_delays.ipynb`](notebooks/ul_delays.ipynb)**. It covers the raw feed, how predictions become observations, data cleaning, punctuality, routes, seasons, weather with a day-level bootstrap, a stop map and the regression model, with all outputs included.

![Dashboard](reports/figures/dashboard.png)

## Key findings

Data: **12,839,126 stop events** on 45,701 trips across **234 UL bus lines**, over **121 service days**: 78 in summer (Jun–Aug 2026) and 43 in late autumn (1 Nov – 14 Dec 2026).
A departure counts as *on time* if it leaves no more than 1 min early and no more than 3 min late.

| | |
|---|---|
| On time | **64.6%** of departures (27.5% late, 7.9% early): **66.4%** in summer, **61.4%** in Nov–Dec |
| Typical delay | median **1.4 min**, 90th percentile **5.8 min** |
| Rush hour | on weekdays, **38%** of departures between 15:00 and 18:00 are late, against **27%** between 10:00 and 14:00. At 16:00 it's 50% in Nov–Dec and 35% in summer. |
| City vs regional | city lines are **75%** on time; regional lines only **60%** |
| Along the route | delay grows from 1.4 min at the first stops to 2.6 min half to two-thirds of the way, then drops back to 1.4 min near the end. That pattern fits recovery time built into the timetable. |

### What makes a bus late, holding everything else fixed?

A logistic regression of "more than 3 min late" on line, hour, weekday, season, snowfall, rain, temperature and **darkness** (sun below the horizon, computed from the sun's position over Uppsala), with standard errors clustered by day:

| Effect (holding the rest fixed) | Odds ratio (95% CI) | In percentage points |
|---|---:|---:|
| **Darkness** | **1.59** (1.48–1.71) | **+8.3 pp** |
| **Snowfall** | **1.52** (1.30–1.78) | **+8.3 pp** in snowy hours |
| Below −5 °C (vs 5–15 °C) | 1.59 (1.35–1.86) | |
| −5 to 0 °C (vs 5–15 °C) | 1.45 (1.25–1.68) | |
| Rain | 1.05 (0.96–1.16), no clear effect | +0.9 pp |
| Summer (vs Nov–Dec) | 0.96 (0.84–1.09), no clear effect | |
| Sunday (vs Wednesday) | 0.68 (0.60–0.76) | |

![Model effects](reports/figures/model_effects.png)

- **Darkness is one of the biggest factors.** It also explains part of the "afternoon rush": against 11:00, the 16:00 odds ratio drops from 1.90 to 1.59 once darkness is in the model, because in November the afternoon peak happens in the dark.
- **Snow holds up.** The adjusted +8.3 pp is close to the raw Nov–Dec difference (+8.0 pp, day-level bootstrap CI +3.8 to +12.3), so it isn't darkness or rush hour in disguise.
- **Summer isn't better in itself.** Once light and weather are accounted for, the season adds nothing: summer's better punctuality comes from long days and no snow or ice.
- **Rain doesn't matter** in either analysis (raw difference −0.4 pp, CI −3.3 to +2.7).

Full tables: [`reports/findings.md`](reports/findings.md), [`reports/model.md`](reports/model.md)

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
                                                                                   ├─►  analysis, model, dashboard
Trafiklab KoDa  ──►  weekly static GTFS  ──►  line & stop names, vehicle type  ────┤
SMHI Open Data  ──►  hourly temp / wind / precipitation (Uppsala Aut)  ────────────┘
```

1. **Download** (`koda.py`, `smhi.py`). KoDa builds archives on demand, so the client polls on HTTP 202, backs off on 429/503, and skips days KoDa reports as missing. Weather comes from the closest active SMHI station: the CSV-only quality-controlled archive combined with the latest-months JSON.
2. **From predictions to observations** (`parse.py`). The real-time feed contains *predicted* delays for upcoming stops, refreshed every ~15 s. For each (trip, service date, stop) I keep the **last prediction made before the bus reached the stop** (with a 60 s grace for feed lag). At that point the prediction is effectively the observed delay. The reduction streams through the snapshots, so a full day (~6,000 snapshots) never sits in memory at once.
3. **Enrich and clean** (`build.py`, `scripts/pipeline.py build`). The table is built **one service day at a time**, from that day's archive plus the next (for trips running past midnight), so memory stays small even at 13 million rows. Trips are joined to weekly timetables, because timetables change mid-season. The cleaning step drops non-bus services, trips with no timetable match, and events whose last prediction was made more than 30 min before the event. Every removal is counted in `clean_report.json`.
4. **City vs regional** is decided from the data rather than hard-coded line numbers: a line is a *city* line if at least 90% of its stop events are within 7 km of Uppsala Central.
5. **Statistics** (`analysis.py`). Raw comparisons use a **bootstrap that resamples whole days**. Departures on the same day share weather and traffic, so resampling individual departures would give falsely narrow confidence intervals.
6. **Model** (`model.py`). A binomial GLM with line fixed effects, fitted on (line, service date, hour) cells. With binomial counts this gives the same estimates as fitting the 12.8 M rows one by one, much faster. Standard errors are clustered by service date. Darkness can only be separated from the hour of day because the data spans two seasons: 16:00 is dark in November but light in July.

## Data quality notes

- **Missing days.** The archives for 4 Jul and 6 Nov are corrupt (invalid 7z header, also after re-downloading), and KoDa has no data at all for 23 Jul – 2 Aug. Those days are excluded.
- **KoDa file names are in local time** despite their "Z" (UTC) suffix. The pipeline uses only the timestamps inside the messages, so the analysis is unaffected.
- **Mid-December timetable change.** On Monday 14 Dec, city lines 1 and 5–10 run 70–150 more trips than on the Monday before, and some regional lines appear or disappear. This is in the timetable itself, not a data error.
- **Removed rows.** 1.6% of stop events were non-bus services (mainly summer ferries), 0.9% had no timetable match and 0.5% had stale predictions. All are dropped and counted.
- Weather comes from a single station (Uppsala Aut), so it describes conditions in the city better than at the far ends of regional lines.
- **Associations, not proven causes.** The model controls for line, hour, weekday, season and weather, but "dark" could still partly stand in for other things that differ for the same hour between November and July (e.g. student and commuter volumes).

## Run it yourself

```bash
pip install -r requirements.txt
cp .env.example .env          # add a free KoDa key from trafiklab.se

python scripts/pipeline.py download --start 2026-06-01 --end 2026-08-31
python scripts/pipeline.py download --start 2026-11-01 --end 2026-12-14
python scripts/pipeline.py parse && python scripts/pipeline.py build
python scripts/pipeline.py report && python scripts/pipeline.py model
jupyter lab notebooks/ul_delays.ipynb   # the analysis walkthrough
streamlit run app/streamlit_app.py
pytest
```

The dashboard runs on the small aggregates in `app/`, so it works without downloading the raw data (~2 GB).

## Project structure

```
src/uldelays/
  koda.py        KoDa API client (polling, retries, backoff, missing days)
  smhi.py        SMHI weather client + nearest-station lookup
  parse.py       GTFS-RT snapshots → observed stop events
  static.py      static GTFS: lines, stops, vehicle types
  build.py       joins, service dates, cleaning, city/regional labels
  analysis.py    punctuality tables, day-level bootstrap, figures
  model.py       solar elevation, logistic regression, odds ratios, marginal effects
notebooks/            step-by-step analysis (start here)
scripts/pipeline.py   CLI for the whole pipeline
app/streamlit_app.py  interactive dashboard
tests/                unit tests on hand-built GTFS-RT feeds, solar position, model
reports/              findings, model results and figures
```

## Data sources

- [Trafiklab – KoDa](https://www.trafiklab.se/api/trafiklab-apis/koda/), historical GTFS and GTFS-Realtime for UL (Upplands Lokaltrafik)
- [SMHI Open Data – meteorological observations](https://opendata.smhi.se/), station 97510 Uppsala Aut

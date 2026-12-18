"""End-to-end pipeline.

    python scripts/pipeline.py download --start 2026-11-01 --end 2026-11-30
    python scripts/pipeline.py parse
    python scripts/pipeline.py build
    python scripts/pipeline.py report
    python scripts/pipeline.py all --start ... --end ...
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uldelays import analysis, build, config, koda, parse, smhi, static  # noqa: E402

log = logging.getLogger("pipeline")
EVENTS = config.INTERIM / "events"
DATASET = config.PROCESSED / "stop_events.parquet"


def daterange(a: date, b: date):
    while a <= b:
        yield a
        a += timedelta(days=1)


def cmd_download(args):
    hours = range(args.first_hour, args.last_hour + 1)
    jobs = [(d, h) for d in daterange(args.start, args.end) for h in hours]
    log.info("Downloading %d hourly archives", len(jobs))
    with ThreadPoolExecutor(args.workers) as ex:
        done = list(ex.map(lambda j: koda.download_rt_hour(*j), jobs))
    log.info("Got %d/%d archives", sum(p is not None for p in done), len(jobs))
    koda.download_static(args.start)


def cmd_parse(args):
    EVENTS.mkdir(parents=True, exist_ok=True)
    archives = sorted((config.RAW / "rt").rglob("*.7z"))
    for i, a in enumerate(archives, 1):
        out = EVENTS / f"{a.parent.name}_{a.stem}.parquet"
        if out.exists():
            continue
        try:
            df = parse.parse_archive(a)
        except Exception as e:  # a corrupt archive should not stop the run
            log.warning("Skipping %s: %s", a, e)
            continue
        df.to_parquet(out, index=False)
        log.info("[%d/%d] %s -> %d events", i, len(archives), a.name, len(df))


def cmd_build(args):
    parts = sorted(EVENTS.glob("*.parquet"))
    events = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    # The same stop event can appear in two hourly files around the boundary.
    events = (events.sort_values("feed_ts")
              .drop_duplicates(["trip_id", "start_date", "stop_sequence"], keep="last"))
    static_archive = sorted((config.RAW / "static").glob("*.7z"))[-1]
    trips, stops = static.lookup_tables(static_archive)
    ts = pd.to_datetime(events["event_ts"], unit="s", utc=True)
    weather = smhi.hourly_weather(ts.min().floor("h"), ts.max().ceil("h"))
    df = build.enrich(events, trips, stops, weather)
    df, report = build.clean(df)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DATASET, index=False)
    (config.PROCESSED / "clean_report.json").write_text(json.dumps(report, indent=2))
    log.info("Dataset: %d rows -> %s", len(df), DATASET)


def cmd_report(args):
    df = pd.read_parquet(DATASET)
    report = json.loads((config.PROCESSED / "clean_report.json").read_text())
    analysis.make_figures(df)
    (config.ROOT / "reports" / "findings.md").write_text(analysis.findings(df, report))
    # Small aggregates for the dashboard, so it runs without the full dataset.
    agg = (df.groupby(["route_short_name", "date", "hour", "is_weekend"])
           .agg(n=("on_time", "size"), on_time=("on_time", "sum"), late=("late", "sum"),
                delay_sum=("delay_min", "sum"), temp_c=("temp_c", "mean"),
                precip_mm=("precip_mm", "mean"))
           .reset_index())
    agg.to_parquet(config.ROOT / "app" / "summary.parquet", index=False)
    stops = (df.groupby(["stop_name"]).agg(n=("late", "size"), late_pct=("late", "mean"),
                                            lat=("stop_lat", "mean"), lon=("stop_lon", "mean"))
             .reset_index())
    stops[stops["n"] >= 300].to_parquet(config.ROOT / "app" / "stops.parquet", index=False)
    log.info("Report written")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("step", choices=["download", "parse", "build", "report", "all"])
    p.add_argument("--start", type=date.fromisoformat)
    p.add_argument("--end", type=date.fromisoformat)
    p.add_argument("--first-hour", type=int, default=0)
    p.add_argument("--last-hour", type=int, default=23)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    steps = ["download", "parse", "build", "report"] if args.step == "all" else [args.step]
    for s in steps:
        globals()[f"cmd_{s}"](args)


if __name__ == "__main__":
    main()

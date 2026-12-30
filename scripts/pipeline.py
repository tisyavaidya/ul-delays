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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
    days = list(daterange(args.start, args.end))
    log.info("Downloading %d daily archives", len(days))
    with ThreadPoolExecutor(args.workers) as ex:
        done = list(ex.map(koda.download_rt_day, days))
    log.info("Got %d/%d archives", sum(p is not None for p in done), len(days))
    for d in daterange(args.start, args.end):  # one timetable per week
        if (d - args.start).days % 7 == 0:
            koda.download_static(d)


def _parse_one(a: Path) -> str:
    out = EVENTS / f"{a.stem}.parquet"
    if out.exists():
        return f"{a.name}: cached"
    try:
        df = parse.parse_archive(a)
    except Exception as e:  # a corrupt archive should not stop the run
        return f"{a.name}: SKIPPED ({e})"
    df.to_parquet(out, index=False)
    return f"{a.name}: {len(df):,} events"


def cmd_parse(args):
    EVENTS.mkdir(parents=True, exist_ok=True)
    archives = sorted((config.RAW / "rt").glob("*.7z"))
    with ProcessPoolExecutor(args.workers) as ex:
        for i, msg in enumerate(ex.map(_parse_one, archives), 1):
            log.info("[%d/%d] %s", i, len(archives), msg)




def cmd_build(args):
    """Build the analysis table one service day at a time (memory stays small).

    Each daily archive covers one local calendar day, so a trip that starts
    late in the evening finishes in the next day's file: a service day is
    built from its own file plus the next one. Service days whose own archive
    is missing (corrupt or absent in KoDa) are skipped, since they'd be partial.
    """
    parts = {pd.Timestamp(p.stem.split("_")[-1]).date(): p for p in sorted(EVENTS.glob("*.parquet"))}
    days = sorted(parts)
    trips, stops = static.lookup_tables_many(sorted((config.RAW / "static").glob("*.zip")))
    weather = smhi.hourly_weather(pd.Timestamp(days[0], tz="UTC") - pd.Timedelta(hours=2),
                                  pd.Timestamp(days[-1], tz="UTC") + pd.Timedelta(days=2))
    out = config.INTERIM / "enriched"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.parquet"):
        old.unlink()
    report: dict = {}
    for d in days:
        nxt = d + pd.Timedelta(days=1)
        ev = pd.concat([pd.read_parquet(parts[d])] + ([pd.read_parquet(parts[nxt])] if nxt in parts else []))
        ev = ev[ev["start_date"] == f"{d:%Y%m%d}"]
        ev = ev.sort_values("feed_ts").drop_duplicates(["trip_id", "start_date", "stop_sequence"], keep="last")
        day, counts = build.filter_rows(build.enrich(ev, trips, stops, weather))
        for k, v in counts.items():
            report[k] = report.get(k, 0) + v
        day = build.slim(day)
        day["date"] = day["date"].astype(str)
        day.to_parquet(out / f"{d}.parquet", index=False)
    log.info("Enriched %d service days", len(days))
    import pyarrow.parquet as pq
    cats = ["trip_id", "start_date", "route_short_name", "stop_name", "weekday", "date"]
    df = pq.read_table(out, read_dictionary=cats).to_pandas()  # text read straight into categoricals
    df["date"] = df["date"].cat.rename_categories(lambda s: pd.Timestamp(s).date())
    service = build.classify_lines(df)
    df["service"] = df["route_short_name"].map(service).astype("category")
    report["service_days"] = len(days)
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
    agg = (df.groupby(["route_short_name", "date", "hour", "is_weekend"], observed=True)
           .agg(n=("on_time", "size"), on_time=("on_time", "sum"), late=("late", "sum"),
                delay_sum=("delay_min", "sum"), temp_c=("temp_c", "mean"),
                precip_mm=("precip_mm", "mean"))
           .reset_index())
    agg.to_parquet(config.ROOT / "app" / "summary.parquet", index=False)
    stops = (df.groupby(["stop_name"], observed=True).agg(n=("late", "size"), late_pct=("late", "mean"),
                                            lat=("stop_lat", "mean"), lon=("stop_lon", "mean"))
             .reset_index())
    stops[stops["n"] >= 300].to_parquet(config.ROOT / "app" / "stops.parquet", index=False)
    log.info("Report written")


def cmd_model(args):
    """Logistic regression with line fixed effects; writes reports/model.md and a forest plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from uldelays import model as M

    df = pd.read_parquet(DATASET, columns=["route_short_name", "date", "hour", "late", "temp_c", "precip_mm",
                                           "is_snowy", "event_time", "weekday"])
    c = M.cells(df)
    del df
    res, cc = M.fit(c)
    orr = M.odds_ratios(res, M.KEY_TERMS)
    ame = {
        "snowfall (in hours with snowfall)": M.marginal_effect(res, cc, "snowfall", cc["snowfall"] == 1),
        "rain (in hours with rain)": M.marginal_effect(res, cc, "rain", cc["rain"] == 1),
        "dark (all hours)": M.marginal_effect(res, cc, "dark"),
    }
    orr.to_csv(config.ROOT / "reports" / "model_odds_ratios.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    o = orr.iloc[::-1]
    y = np.arange(len(o))
    sig = (o["95% CI low"] > 1) | (o["95% CI high"] < 1)
    ax.errorbar(o["odds ratio"], y, xerr=[o["odds ratio"] - o["95% CI low"], o["95% CI high"] - o["odds ratio"]],
                fmt="none", ecolor="#8d99ae", capsize=3)
    ax.scatter(o["odds ratio"], y, color=np.where(sig, "#e07a1f", "#8d99ae"), zorder=3)
    ax.axvline(1, color="black", lw=0.8)
    ax.set_yticks(y, o.index)
    ax.set_xscale("log")
    ticks = [0.6, 0.8, 1, 1.25, 1.5, 2]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("odds ratio of a late departure (log scale; 95% CI clustered by day)")
    ax.set_title("What predicts a late bus, holding everything else fixed", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "model_effects.png", dpi=150)
    plt.close(fig)
    (config.ROOT / "reports" / "model.md").write_text(
        "# Logistic regression: P(late > 3 min)\n\n"
        f"Binomial GLM on {len(cc):,} (line, service date, hour) cells = {int(cc['n'].sum()):,} departures, "
        f"{cc['line'].nunique()} lines, {cc['date'].nunique()} service days. Line, hour, weekday, temperature band "
        "and season as categorical controls; standard errors clustered by service date.\n\n"
        "## Odds ratios\n\n" + orr.round(3).to_markdown() +
        "\n\n## Average marginal effects (percentage points)\n\n" +
        pd.Series(ame).round(2).to_frame("pp").to_markdown() + "\n")
    log.info("Model written to reports/model.md")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("step", choices=["download", "parse", "build", "report", "model", "all"])
    p.add_argument("--start", type=date.fromisoformat)
    p.add_argument("--end", type=date.fromisoformat)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    steps = ["download", "parse", "build", "report", "model"] if args.step == "all" else [args.step]
    for s in steps:
        globals()[f"cmd_{s}"](args)


if __name__ == "__main__":
    main()

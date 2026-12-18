"""Assemble the analysis table: stop events + line/stop names + weather."""
from __future__ import annotations

import pandas as pd

from . import config


def enrich(events: pd.DataFrame, trips: pd.DataFrame, stops: pd.DataFrame,
           weather: pd.DataFrame | None) -> pd.DataFrame:
    df = events.drop(columns=["route_id"], errors="ignore")
    df = df.merge(trips, on="trip_id", how="left").merge(stops, on="stop_id", how="left")

    ts = pd.to_datetime(df["event_ts"], unit="s", utc=True)
    local = ts.dt.tz_convert(config.TIMEZONE)
    df["event_time"] = local
    df["date"] = local.dt.date
    df["hour"] = local.dt.hour
    df["weekday"] = local.dt.day_name()
    df["is_weekend"] = local.dt.dayofweek >= 5
    df["delay_min"] = df["delay_s"] / 60
    df["on_time"] = df["delay_s"].between(-config.EARLY_S, config.LATE_S)
    df["late"] = df["delay_s"] > config.LATE_S
    df["early"] = df["delay_s"] < -config.EARLY_S

    # How much delay a trip picks up at each stop relative to the previous one.
    df = df.sort_values(["trip_id", "start_date", "stop_sequence"])
    df["delay_added_s"] = df.groupby(["trip_id", "start_date"])["delay_s"].diff()

    if weather is not None and not weather.empty:
        df["hour_utc"] = ts.dt.floor("h")
        df = df.merge(weather, on="hour_utc", how="left").drop(columns="hour_utc")
    return df.reset_index(drop=True)


def clean(df: pd.DataFrame, max_abs_delay_s: int = 3 * 3600) -> tuple[pd.DataFrame, dict]:
    """Drop rows that cannot be real and report what was removed."""
    report = {"rows_in": len(df)}
    df = df.dropna(subset=["delay_s"])
    bad = df["delay_s"].abs() > max_abs_delay_s  # >3h off is a data glitch, not a delay
    report["implausible_delay"] = int(bad.sum())
    df = df[~bad]
    stale = df["lead_s"] > 30 * 60  # last prediction made >30 min before the event
    report["stale_prediction"] = int(stale.sum())
    df = df[~stale]
    report["rows_out"] = len(df)
    return df, report

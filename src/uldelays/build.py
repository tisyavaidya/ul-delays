"""Assemble the analysis table: stop events + line/stop names + weather."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def enrich(events: pd.DataFrame, trips: pd.DataFrame, stops: pd.DataFrame,
           weather: pd.DataFrame | None) -> pd.DataFrame:
    df = events.drop(columns=["route_id"], errors="ignore")
    df = df.merge(trips, on="trip_id", how="left").merge(stops, on="stop_id", how="left")

    ts = pd.to_datetime(df["event_ts"], unit="s", utc=True)
    local = ts.dt.tz_convert(config.TIMEZONE)
    df["event_time"] = local
    # Group by the trip's service date, so a trip that runs past midnight
    # still belongs to the day it started.
    service_day = pd.to_datetime(df["start_date"], format="%Y%m%d")
    df["date"] = service_day.dt.date
    df["weekday"] = service_day.dt.day_name()
    df["is_weekend"] = service_day.dt.dayofweek >= 5
    df["hour"] = local.dt.hour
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


def classify_lines(df: pd.DataFrame, radius_km: float = 7.0) -> pd.Series:
    """Label each line 'city' or 'regional' from where it actually stops.

    A line counts as a city line if at least 90% of its stop events are within
    `radius_km` of Uppsala Central. This avoids hard-coding line numbers.
    """
    lat0, lon0 = 59.8586, 17.6389
    dx = (df["stop_lon"] - lon0) * 111.32 * np.cos(np.radians(lat0))
    dy = (df["stop_lat"] - lat0) * 110.57
    inside = (np.hypot(dx, dy) <= radius_km).groupby(df["route_short_name"]).mean()
    return inside.map(lambda share: "city" if share >= 0.9 else "regional")


def clean(df: pd.DataFrame, max_abs_delay_s: int = 3 * 3600) -> tuple[pd.DataFrame, dict]:
    """Drop rows that cannot be real and report what was removed."""
    df, report = filter_rows(df, max_abs_delay_s)
    df = df.assign(service=df["route_short_name"].map(classify_lines(df)))
    return df, report


# Columns kept in the analysis table (the rest are only needed while building it).
KEEP = ["trip_id", "start_date", "stop_sequence", "event_ts", "delay_s", "route_short_name",
        "stop_name", "stop_lat", "stop_lon", "event_time", "date", "weekday", "is_weekend", "hour",
        "delay_min", "on_time", "late", "early", "delay_added_s", "temp_c", "wind_ms", "precip_mm",
        "is_snowy"]


def slim(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the analysis columns and store floats as float32 to save memory."""
    df = df[[c for c in KEEP if c in df]].copy()
    for c in df.select_dtypes("float64"):
        df[c] = df[c].astype("float32")
    return df


def filter_rows(df: pd.DataFrame, max_abs_delay_s: int = 3 * 3600) -> tuple[pd.DataFrame, dict]:
    """Row-level filters (no cross-day information needed), with counts."""
    report = {"rows_in": len(df)}
    unmatched = df["route_short_name"].isna()
    report["no_timetable_match"] = int(unmatched.sum())
    df = df[~unmatched]
    not_bus = df["route_type"].astype(str) != "700"  # ferry / dial-a-ride
    report["not_bus"] = int(not_bus.sum())
    df = df[~not_bus]
    df = df.dropna(subset=["delay_s"])
    bad = df["delay_s"].abs() > max_abs_delay_s  # >3h off is a data glitch, not a delay
    report["implausible_delay"] = int(bad.sum())
    df = df[~bad]
    stale = df["lead_s"] > 30 * 60  # last prediction made >30 min before the event
    report["stale_prediction"] = int(stale.sum())
    df = df[~stale]
    report["rows_out"] = len(df)
    return df, report

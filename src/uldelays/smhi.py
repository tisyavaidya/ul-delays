"""Hourly weather observations for Uppsala from SMHI's open data API."""
from __future__ import annotations

import logging
import math

import pandas as pd
import requests

from . import config

log = logging.getLogger(__name__)


def _get(path: str) -> dict:
    r = requests.get(f"{config.SMHI_BASE}/{path}", timeout=60)
    r.raise_for_status()
    return r.json()


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


def nearest_station(param: int) -> tuple[str, str]:
    """Return (id, name) of the closest active station that reports `param`."""
    stations = [s for s in _get(f"parameter/{param}.json")["station"] if s.get("active")]
    best = min(stations, key=lambda s: _haversine_km(
        config.UPPSALA_LAT, config.UPPSALA_LON, s["latitude"], s["longitude"]))
    return str(best["key"]), best["name"]


def _archive_series(param: int, station: str) -> pd.Series:
    """Quality-controlled history; SMHI only serves this period as CSV."""
    url = f"{config.SMHI_BASE}/parameter/{param}/station/{station}/period/corrected-archive/data.csv"
    r = requests.get(url, timeout=120)
    if r.status_code != 200:
        log.warning("SMHI archive %s/%s unavailable (%s)", param, station, r.status_code)
        return pd.Series(dtype=float)
    lines = r.content.decode("utf-8-sig").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("Datum;Tid (UTC)"))
    rows = [l.split(";")[:3] for l in lines[start + 1:] if l and l[0].isdigit()]
    df = pd.DataFrame(rows, columns=["d", "t", "v"])
    idx = pd.to_datetime(df["d"] + " " + df["t"], utc=True)
    return pd.Series(pd.to_numeric(df["v"], errors="coerce").values, index=idx)


def _series(param: int, station: str, period: str) -> pd.Series:
    if period == "corrected-archive":
        return _archive_series(param, station)
    try:
        data = _get(f"parameter/{param}/station/{station}/period/{period}/data.json")
    except requests.HTTPError as e:
        log.warning("SMHI %s/%s/%s unavailable: %s", param, station, period, e)
        return pd.Series(dtype=float)
    vals = data.get("value") or []
    if not vals:
        return pd.Series(dtype=float)
    df = pd.DataFrame(vals)
    idx = pd.to_datetime(df["date"], unit="ms", utc=True)
    return pd.Series(pd.to_numeric(df["value"], errors="coerce").values, index=idx)


def hourly_weather(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Hourly temp/wind/precipitation between `start` and `end` (UTC-aware)."""
    cols = {}
    for name, param in config.SMHI_PARAMS.items():
        station = config.SMHI_STATION
        if station is None:
            station, sname = nearest_station(param)
            log.info("SMHI param %s -> station %s (%s)", param, station, sname)
        # corrected-archive covers older data, latest-months the last ~4 months
        s = pd.concat([_series(param, station, "corrected-archive"),
                       _series(param, station, "latest-months")])
        s = s[~s.index.duplicated(keep="last")].sort_index()
        cols[name] = s.loc[start:end]
    df = pd.DataFrame(cols)
    df.index.name = "hour_utc"
    df = df.resample("1h").mean()
    # Missing readings stay NaN: treating them as "dry" would bias the weather effect.
    df["is_snowy"] = (df["precip_mm"] > 0) & (df["temp_c"] <= 0.5)
    return df.reset_index()

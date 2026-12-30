"""Download historical GTFS-Realtime and static GTFS archives from Trafiklab KoDa.

KoDa prepares archives on demand: the first request for a date/hour usually
returns HTTP 202 while the file is built, so we poll until it is ready.
"""
from __future__ import annotations

import logging
import time
from datetime import date
from pathlib import Path

import requests

from . import config

log = logging.getLogger(__name__)


def _download(url: str, params: dict, dest: Path, max_wait_s: int = 1800) -> Path | None:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    waited, delay = 0, 5
    while waited <= max_wait_s:
        r = requests.get(url, params=params, timeout=120, stream=True)
        if r.status_code == 200:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
            tmp.rename(dest)
            return dest
        # 202: archive is being prepared; 429/5xx: server busy, back off and retry
        if r.status_code in (202, 429, 500, 502, 503, 504):
            time.sleep(delay)
            waited += delay
            delay = min(delay * 2, 60)
            continue
        # KoDa answers 400 "does not exist" for days missing from its archive.
        if r.status_code == 404 or (r.status_code == 400 and "does not exist" in r.text):
            log.warning("No data in KoDa for %s", params.get("date"))
            return None
        r.raise_for_status()
    log.error("Timed out waiting for %s %s", url, params)
    return None


def download_rt_day(day: date) -> Path | None:
    """Download a full day of TripUpdates snapshots (a .7z of ~6000 protobuf files)."""
    url = f"{config.KODA_BASE}/gtfs-rt/{config.KODA_OPERATOR}/{config.KODA_FEED}"
    dest = config.RAW / "rt" / f"{config.KODA_FEED}_{day:%Y-%m-%d}.7z"
    params = {"date": f"{day:%Y-%m-%d}", "key": config.koda_key()}
    return _download(url, params, dest)


def download_static(day: date) -> Path | None:
    """Download the static GTFS feed (routes, trips, stops) valid on `day`."""
    url = f"{config.KODA_BASE}/gtfs-static/{config.KODA_OPERATOR}"
    dest = config.RAW / "static" / f"{day:%Y-%m-%d}.zip"
    params = {"date": f"{day:%Y-%m-%d}", "key": config.koda_key()}
    return _download(url, params, dest)

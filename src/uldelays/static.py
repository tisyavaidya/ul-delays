"""Read the static GTFS feed to give routes and stops human-readable names."""
from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import py7zr


def _read_tables(archive: Path, names: list[str]) -> dict[str, pd.DataFrame]:
    with tempfile.TemporaryDirectory() as tmp:
        if zipfile.is_zipfile(archive):
            zipfile.ZipFile(archive).extractall(tmp)
        else:
            with py7zr.SevenZipFile(archive) as z:
                z.extractall(tmp)
        # Some archives wrap a nested GTFS zip; unpack it too.
        for inner in Path(tmp).rglob("*.zip"):
            zipfile.ZipFile(inner).extractall(inner.parent)
        out = {}
        for n in names:
            hits = list(Path(tmp).rglob(f"{n}.txt"))
            out[n] = pd.read_csv(hits[0], dtype=str) if hits else pd.DataFrame()
        return out


def lookup_tables(archive: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (trips, stops).

    `trips` maps every trip_id to its line. The realtime feed's own route_id is
    often blank, so the static trips table is the reliable link.
    """
    t = _read_tables(archive, ["routes", "trips", "stops"])
    routes = t["routes"].reindex(columns=["route_id", "route_short_name", "route_long_name", "route_type"])
    trips = (t["trips"].reindex(columns=["trip_id", "route_id", "direction_id"])
             .merge(routes, on="route_id", how="left"))
    stops = t["stops"].reindex(columns=["stop_id", "stop_name", "stop_lat", "stop_lon"])
    stops[["stop_lat", "stop_lon"]] = stops[["stop_lat", "stop_lon"]].astype(float)
    return trips, stops


def lookup_tables_many(archives: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Union several weekly timetables: trips and stops change over a season."""
    parts = [lookup_tables(a) for a in archives]
    trips = pd.concat([p[0] for p in parts]).drop_duplicates("trip_id", keep="last")
    stops = pd.concat([p[1] for p in parts]).drop_duplicates("stop_id", keep="last")
    return trips, stops

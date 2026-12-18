"""Turn raw GTFS-Realtime TripUpdates snapshots into one row per stop event.

The feed is a stream of *predictions*: every few seconds UL publishes the
expected delay at each upcoming stop of every active trip. To estimate what
actually happened at a stop, we keep the prediction made closest to (but not
after) the moment the bus was there. At that point the prediction is
effectively an observation.
"""
from __future__ import annotations

import io
import logging
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd
import py7zr
from google.transit import gtfs_realtime_pb2

log = logging.getLogger(__name__)

# How long after the event a snapshot may still be used (feeds lag slightly).
GRACE_S = 60


def _iter_pb_bytes(archive: Path) -> Iterator[bytes]:
    """Yield the raw bytes of every protobuf file inside a .7z or .zip archive."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for name in sorted(zf.namelist()):
                if name.endswith(".pb"):
                    yield zf.read(name)
        return
    with tempfile.TemporaryDirectory() as tmp, py7zr.SevenZipFile(archive) as z:
        z.extractall(tmp)
        for f in sorted(Path(tmp).rglob("*.pb")):
            yield f.read_bytes()


def snapshot_rows(raw: bytes) -> list[tuple]:
    """Parse one FeedMessage into (feed_ts, trip, start_date, route, seq, stop, event_ts, delay)."""
    msg = gtfs_realtime_pb2.FeedMessage()
    msg.ParseFromString(raw)
    feed_ts = msg.header.timestamp
    rows = []
    for ent in msg.entity:
        if not ent.HasField("trip_update"):
            continue
        tu = ent.trip_update
        trip = tu.trip
        if trip.schedule_relationship == trip.CANCELED:
            continue
        for stu in tu.stop_time_update:
            if stu.schedule_relationship in (stu.SKIPPED, stu.NO_DATA):
                continue
            ev = stu.departure if stu.HasField("departure") else stu.arrival
            if not ev.HasField("time") or not ev.HasField("delay"):
                continue
            rows.append((feed_ts, trip.trip_id, trip.start_date, trip.route_id,
                         stu.stop_sequence, stu.stop_id, ev.time, ev.delay))
    return rows


COLS = ["feed_ts", "trip_id", "start_date", "route_id",
        "stop_sequence", "stop_id", "event_ts", "delay_s"]


def stop_events(snapshots: Iterable[bytes]) -> pd.DataFrame:
    """Reduce many prediction snapshots to one observed delay per stop event."""
    # An hour of snapshots can hold millions of predictions, so instead of
    # materialising them all we keep only the latest usable one per stop event.
    best: dict[tuple, tuple] = {}
    for raw in snapshots:
        for r in snapshot_rows(raw):
            feed_ts, trip, start, _, seq, _, event_ts, _ = r
            if feed_ts > event_ts + GRACE_S:   # made after the bus had left
                continue
            k = (trip, start, seq)
            if k not in best or feed_ts >= best[k][0]:
                best[k] = r
    df = pd.DataFrame(list(best.values()), columns=COLS)
    df["lead_s"] = df["event_ts"] - df["feed_ts"]  # how stale the last prediction was
    return df


def parse_archive(archive: Path) -> pd.DataFrame:
    return stop_events(_iter_pb_bytes(archive))

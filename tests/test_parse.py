"""Unit tests for the snapshot -> stop-event reduction, using hand-built feeds."""
import sys
from pathlib import Path

import pandas as pd
from google.transit import gtfs_realtime_pb2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uldelays import build, parse  # noqa: E402


def feed(ts, updates, canceled=False):
    """updates: list of (trip_id, stop_sequence, event_time, delay)."""
    m = gtfs_realtime_pb2.FeedMessage()
    m.header.gtfs_realtime_version = "2.0"
    m.header.timestamp = ts
    for i, (trip, seq, t, d) in enumerate(updates):
        e = m.entity.add()
        e.id = str(i)
        e.trip_update.trip.trip_id = trip
        e.trip_update.trip.start_date = "20261201"
        if canceled:
            e.trip_update.trip.schedule_relationship = gtfs_realtime_pb2.TripDescriptor.CANCELED
        s = e.trip_update.stop_time_update.add()
        s.stop_sequence = seq
        s.stop_id = f"S{seq}"
        s.departure.time = t
        s.departure.delay = d
    return m.SerializeToString()


def test_keeps_latest_prediction_before_event():
    snaps = [
        feed(1000, [("T1", 1, 1300, 60)]),    # early guess: 1 min late
        feed(1200, [("T1", 1, 1420, 180)]),   # closer: 3 min late
        feed(1500, [("T1", 1, 1480, 240)]),   # after the bus left (+20 s): still within grace
        feed(1700, [("T1", 1, 1480, 999)]),   # long after: must be ignored
    ]
    df = parse.stop_events(snaps)
    assert len(df) == 1
    assert df.iloc[0]["delay_s"] == 240
    assert df.iloc[0]["lead_s"] == -20


def test_canceled_trips_are_dropped():
    df = parse.stop_events([feed(1000, [("T1", 1, 1300, 60)], canceled=True)])
    assert df.empty


def test_separate_stops_are_separate_events():
    df = parse.stop_events([feed(1000, [("T1", 1, 1100, 0), ("T1", 2, 1300, 30)])])
    assert sorted(df["stop_sequence"]) == [1, 2]


def test_enrich_and_clean():
    events = parse.stop_events([feed(1000, [("T1", 1, 1100, 0), ("T1", 2, 1300, 400),
                                            ("T1", 3, 1500, 99999)])])
    trips = pd.DataFrame({"trip_id": ["T1"], "route_id": ["R"], "direction_id": ["0"],
                          "route_short_name": ["801"], "route_long_name": [""],
                          "route_type": ["700"]})
    stops = pd.DataFrame({"stop_id": ["S1", "S2", "S3"], "stop_name": ["A", "B", "C"],
                          "stop_lat": [59.8] * 3, "stop_lon": [17.6] * 3})
    df, rep = build.clean(build.enrich(events, trips, stops, None))
    assert rep["implausible_delay"] == 1
    assert list(df["on_time"]) == [True, False]
    assert df["delay_added_s"].iloc[1] == 400

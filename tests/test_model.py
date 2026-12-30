"""Tests for the sun-position calculation and the regression model."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uldelays import model as M  # noqa: E402


def test_solar_elevation_matches_known_values_for_uppsala():
    ts = pd.Series(pd.to_datetime(["2026-06-21 10:15", "2026-12-21 11:00", "2026-12-21 15:00"], utc=True))
    elev = M.solar_elevation(ts)
    # Midsummer noon ~53°, midwinter noon ~6.7°, 16:00 local in December: below the horizon.
    assert abs(elev[0] - 53.1) < 1 and abs(elev[1] - 6.7) < 1 and elev[2] < 0


def test_model_recovers_a_known_snow_effect():
    """Simulate cells where snow multiplies the odds of being late by 2 and check the fit finds ~2."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2026-06-01", periods=60, freq="D").append(pd.date_range("2026-11-01", periods=40, freq="D"))
    rows = []
    for d in days:
        snowy_day = d.month == 11 and rng.random() < 0.3
        for line in ["1", "2", "3", "801"]:
            for hour in range(6, 23):
                snow = int(snowy_day and hour % 3 == 0)
                logit = -1.0 + (0.4 if line == "801" else 0) + 0.3 * (hour == 16) + np.log(2) * snow
                n = 200
                late = rng.binomial(n, 1 / (1 + np.exp(-logit)))
                t = pd.Timestamp(d.date()).tz_localize("Europe/Stockholm") + pd.Timedelta(hours=hour)
                rows.append({"route_short_name": line, "date": d.date(), "hour": hour, "late": late, "n": n,
                             "temp_c": rng.normal(12 if d.month == 6 else 0, 5), "precip_mm": 0.5 if (snow or rng.random() < 0.1) else 0.0,
                             "is_snowy": bool(snow), "event_time": t, "weekday": d.day_name()})
    cells_in = pd.DataFrame(rows)
    # Expand counts to individual departures, as the pipeline would provide them.
    df = cells_in.loc[cells_in.index.repeat(cells_in["n"])].copy()
    df["late"] = np.concatenate([np.r_[np.ones(k, bool), np.zeros(n - k, bool)]
                                 for k, n in zip(cells_in["late"], cells_in["n"])])
    res, _ = M.fit(M.cells(df.drop(columns="n")), include_dark=False, min_departures=100)
    snow_or = np.exp(res.params["snowfall"])
    assert 1.6 < snow_or < 2.5, snow_or

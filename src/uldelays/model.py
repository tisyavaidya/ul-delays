"""What predicts a late departure, holding everything else fixed?

The descriptive analysis shows that snowy hours have more late departures,
but snowy hours also differ in other ways: in November–December they are
dark, often in rush hour, on particular weekdays, on particular lines. This
module fits a logistic regression of "late (> 3 min)" on all of those at
once, so each effect is estimated *holding the others fixed*.

Model (binomial GLM with logit link, line fixed effects):

    logit P(late) = line + hour + weekday + season
                    + snowfall + rain + temperature band + dark

* Departures are aggregated to (line, service date, hour) cells with counts
  of late and total departures. With binomial counts this gives exactly the
  same estimates as fitting the millions of individual departures, much faster.
* Standard errors are **clustered by service date**: departures on the same
  day share weather, traffic and incidents, so treating them as independent
  would make the confidence intervals far too narrow (the same reason the
  descriptive analysis bootstraps whole days).
* Line enters as a fixed effect (one coefficient per line). There are
  thousands of departures per line, so the estimates are stable, and no
  distributional assumption about lines is needed, unlike a random effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from . import config


def solar_elevation(ts_utc: pd.Series, lat: float = config.UPPSALA_LAT,
                    lon: float = config.UPPSALA_LON) -> np.ndarray:
    """Sun's elevation angle in degrees (NOAA approximation, accurate to ~0.5°)."""
    t = pd.DatetimeIndex(ts_utc)
    doy = t.dayofyear.values
    hour = t.hour.values + t.minute.values / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)       # fractional year (radians)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))  # minutes
    solar_time = hour * 60 + eqtime + 4 * lon                 # minutes, UTC input
    ha = np.radians(solar_time / 4 - 180)
    phi = np.radians(lat)
    cos_zen = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    return 90 - np.degrees(np.arccos(np.clip(cos_zen, -1, 1)))


def cells(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate departures to (line, service date, hour) with late/total counts."""
    d = df.dropna(subset=["temp_c", "route_short_name"])
    g = (d.groupby(["route_short_name", "date", "hour"], observed=True)
         .agg(n=("late", "size"), late=("late", "sum"), temp_c=("temp_c", "mean"),
              precip_mm=("precip_mm", "mean"), is_snowy=("is_snowy", "max"),
              event_time=("event_time", "min"), weekday=("weekday", "first"))
         .reset_index())
    # Darkness at the middle of the hour the departures happened in.
    mid = pd.to_datetime(g["event_time"], utc=True).dt.floor("h") + pd.Timedelta(minutes=30)
    g["sun_elev"] = solar_elevation(mid)
    g["dark"] = (g["sun_elev"] < 0).astype(int)
    g["snowfall"] = g["is_snowy"].fillna(False).astype(int)
    g["rain"] = ((g["precip_mm"].fillna(0) > 0) & (g["snowfall"] == 0)).astype(int)
    g["temp_band"] = pd.cut(g["temp_c"], [-40, -5, 0, 5, 15, 40],
                            labels=["below -5", "-5 to 0", "0 to 5", "5 to 15", "above 15"])
    g["hour_c"] = g["hour"].where(g["hour"].between(5, 23), 0).astype(str)  # 00-04 pooled as "night"
    month = pd.to_datetime(g["date"]).dt.month
    g["season"] = np.where(month.isin([6, 7, 8]), "summer", "autumn")
    g["line"] = g["route_short_name"].astype(str)
    return g


def fit(c: pd.DataFrame, include_dark: bool = True, min_departures: int = 1000):
    """Binomial GLM with line fixed effects and day-clustered standard errors.

    Lines with fewer than `min_departures`, or that are never (or always) late,
    are left out: their fixed effect would be unstable or infinite.
    Darkness can only be separated from the hour of day when the data spans
    seasons (in Nov-Dec, 16:00 is always dark; in summer it never is).
    """
    by_line = c.groupby("line").agg(n=("n", "sum"), late=("late", "sum"))
    ok = by_line[(by_line["n"] >= min_departures) & (by_line["late"] > 0) & (by_line["late"] < by_line["n"])].index
    c = c[c["line"].isin(ok) & c["temp_band"].notna()].copy()
    # Plain strings, so temperature bands that never occur (e.g. > 15 °C in
    # December) don't become all-zero columns in the design matrix.
    c["temp_band"] = c["temp_band"].astype(str)
    seasons = c["season"].nunique() > 1
    rhs = ("C(line) + C(hour_c, Treatment('11')) + C(weekday, Treatment('Wednesday'))"
           " + snowfall + rain + C(temp_band, Treatment('5 to 15'))"
           + (" + dark" if include_dark else "")
           + (" + C(season, Treatment('autumn'))" if seasons else ""))
    c["not_late"] = c["n"] - c["late"]
    groups = pd.factorize(c["date"])[0]
    model = smf.glm(f"late + not_late ~ {rhs}", data=c, family=sm.families.Binomial())
    return model.fit(cov_type="cluster", cov_kwds={"groups": groups}), c


def odds_ratios(res, terms: dict[str, str]) -> pd.DataFrame:
    """Odds ratios with 95% CIs for the named coefficients (label: parameter name)."""
    ci = res.conf_int()
    rows = {}
    for label, name in terms.items():
        if name in res.params:
            rows[label] = {"odds ratio": np.exp(res.params[name]), "95% CI low": np.exp(ci.loc[name, 0]),
                           "95% CI high": np.exp(ci.loc[name, 1]), "p": res.pvalues[name]}
    return pd.DataFrame(rows).T


def marginal_effect(res, c: pd.DataFrame, var: str, where: pd.Series | None = None) -> float:
    """Average change in P(late), in percentage points, from switching `var` 0 -> 1.

    Computed over the cells in `where` (e.g. only the hours when it snowed),
    weighting by number of departures.
    """
    sub = c if where is None else c[where]
    p1 = res.predict(sub.assign(**{var: 1}))
    p0 = res.predict(sub.assign(**{var: 0}))
    return float(np.average(p1 - p0, weights=sub["n"]) * 100)


KEY_TERMS = {
    "snowfall": "snowfall",
    "rain": "rain",
    "dark (sun below horizon)": "dark",
    "temperature below -5 °C (vs 5–15)": "C(temp_band, Treatment('5 to 15'))[T.below -5]",
    "temperature -5 to 0 °C (vs 5–15)": "C(temp_band, Treatment('5 to 15'))[T.-5 to 0]",
    "temperature 0 to 5 °C (vs 5–15)": "C(temp_band, Treatment('5 to 15'))[T.0 to 5]",
    "16:00 (vs 11:00)": "C(hour_c, Treatment('11'))[T.16]",
    "08:00 (vs 11:00)": "C(hour_c, Treatment('11'))[T.8]",
    "Saturday (vs Wednesday)": "C(weekday, Treatment('Wednesday'))[T.Saturday]",
    "Sunday (vs Wednesday)": "C(weekday, Treatment('Wednesday'))[T.Sunday]",
    "summer (vs Nov–Dec)": "C(season, Treatment('autumn'))[T.summer]",
}

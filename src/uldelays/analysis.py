"""Summary statistics and figures for the delay dataset."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

BLUE, ORANGE, GREY = "#2a6f97", "#e07a1f", "#8d99ae"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def punctuality(df: pd.DataFrame, by: str | list[str], min_n: int = 200) -> pd.DataFrame:
    g = df.groupby(by)
    out = pd.DataFrame({
        "n": g.size(),
        "on_time_pct": g["on_time"].mean() * 100,
        "late_pct": g["late"].mean() * 100,
        "median_delay_min": g["delay_min"].median(),
        "p90_delay_min": g["delay_min"].quantile(0.9),
    })
    return out[out["n"] >= min_n]


def bootstrap_diff(a: pd.Series, b: pd.Series, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Difference in means (a - b) with a 95% bootstrap CI.

    Resamples whole days, not individual stop events: events on the same day
    share weather and traffic, so treating them as independent would make the
    interval far too narrow.
    """
    rng = np.random.default_rng(seed)
    a_days, b_days = a.groupby(level=0).mean(), b.groupby(level=0).mean()
    diffs = [rng.choice(a_days.values, len(a_days)).mean() - rng.choice(b_days.values, len(b_days)).mean()
             for _ in range(n)]
    return float(a_days.mean() - b_days.mean()), *np.percentile(diffs, [2.5, 97.5])


def _propagation(df: pd.DataFrame) -> pd.DataFrame:
    """Mean/median delay by position along the trip, in 10% bins."""
    d = df[["trip_id", "start_date", "stop_sequence", "delay_min"]]
    pos = d.groupby(["trip_id", "start_date"])["stop_sequence"].rank(pct=True)
    pos_bin = (pos * 10).clip(upper=9.999).astype(int) * 10
    return d.groupby(pos_bin)["delay_min"].agg(["mean", "median"])


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def make_figures(df: pd.DataFrame) -> dict[str, str]:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    paths = {}

    def save(fig, name):
        p = config.FIGURES / f"{name}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths[name] = str(p.relative_to(config.ROOT))

    # 1. Delay distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["delay_min"].clip(-5, 15), bins=np.arange(-5, 15.25, 0.25), color=BLUE)
    ax.axvspan(-config.EARLY_S / 60, config.LATE_S / 60, color=ORANGE, alpha=0.12, label="on time")
    ax.legend(frameon=False)
    _style(ax, "How late are UL departures?", "delay (minutes, clipped to −5…15)", "stop events")
    save(fig, "delay_distribution")

    # 2. Punctuality by hour, weekday vs weekend
    fig, ax = plt.subplots(figsize=(8, 4))
    for wk, color, label in [(False, BLUE, "weekdays"), (True, ORANGE, "weekends")]:
        s = punctuality(df[df["is_weekend"] == wk], "hour", min_n=100)["late_pct"]
        ax.plot(s.index, s.values, marker="o", color=color, label=label)
    ax.legend(frameon=False)
    _style(ax, "Share of departures more than 3 min late, by hour", "hour of day", "% late")
    save(fig, "late_by_hour")

    # 3. Worst and best lines
    lines = punctuality(df, "route_short_name", min_n=1000).sort_values("late_pct")
    pick = pd.concat([lines.head(8), lines.tail(8)]).drop_duplicates()
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [ORANGE if v >= lines["late_pct"].median() else BLUE for v in pick["late_pct"]]
    ax.barh(pick.index.astype(str), pick["late_pct"], color=colors)
    _style(ax, "Most and least punctual lines", "% of departures >3 min late", "line")
    ax.grid(axis="x", alpha=0.3)
    save(fig, "lines_ranked")

    # 4. Delay builds up along a trip
    prop = _propagation(df)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(prop.index, prop["mean"], marker="o", color=BLUE, label="mean")
    ax.plot(prop.index, prop["median"], marker="o", color=GREY, label="median")
    ax.legend(frameon=False)
    _style(ax, "Delay accumulates along the route", "% of the way through the trip", "delay (min)")
    save(fig, "delay_propagation")

    # 5. Weather
    if "temp_c" in df:
        w = df.dropna(subset=["temp_c"]).copy()
        w["temp_bin"] = pd.cut(w["temp_c"], [-40, -10, -5, 0, 5, 10, 15, 40],
                               labels=["below −10", "−10 to −5", "−5 to 0", "0 to 5",
                                       "5 to 10", "10 to 15", "above 15"])
        t = w.groupby("temp_bin", observed=True)["late"].agg(["mean", "size"])
        t = t[t["size"] >= 500]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(t.index.astype(str), t["mean"] * 100, color=BLUE)
        _style(ax, "Lateness by air temperature", "temperature (°C)", "% late")
        save(fig, "late_by_temperature")
    return paths


def findings(df: pd.DataFrame, clean_report: dict) -> str:
    """Write the headline numbers as markdown, computed from the data."""
    days = df["date"].nunique()
    lines = punctuality(df, "route_short_name", min_n=1000).sort_values("late_pct")
    hours = punctuality(df[~df["is_weekend"] & df["hour"].between(6, 22)], "hour", min_n=200)
    out = [
        "# Findings",
        "",
        f"Data: **{len(df):,} stop events** on **{df['trip_id'].nunique():,} trips** over "
        f"**{days} days** ({df['date'].min()} to {df['date'].max()}), "
        f"{df['route_short_name'].nunique()} lines.",
        f"Cleaning removed {clean_report['no_timetable_match']:,} events with no timetable match, "
        f"{clean_report['not_bus']:,} non-bus events (ferries, dial-a-ride), "
        f"{clean_report['implausible_delay']:,} implausible delays and "
        f"{clean_report['stale_prediction']:,} events with stale predictions "
        f"({clean_report['rows_in']:,} → {clean_report['rows_out']:,} rows).",
        "",
        "## Headline",
        f"- On time (−{config.EARLY_S // 60} to +{config.LATE_S // 60} min): "
        f"**{df['on_time'].mean():.1%}**; late: **{df['late'].mean():.1%}**; "
        f"early: **{df['early'].mean():.1%}**.",
        f"- Median delay **{df['delay_min'].median():.1f} min**, 90th percentile "
        f"**{df['delay_min'].quantile(0.9):.1f} min**.",
        f"- Worst weekday hour (06–22): **{hours['late_pct'].idxmax()}:00** "
        f"({hours['late_pct'].max():.1f}% late); best: **{hours['late_pct'].idxmin()}:00** "
        f"({hours['late_pct'].min():.1f}%).",
    ]
    if len(lines):
        out.append(f"- Least punctual line: **{lines.index[-1]}** ({lines['late_pct'].iloc[-1]:.1f}% late); "
                   f"most punctual: **{lines.index[0]}** ({lines['late_pct'].iloc[0]:.1f}%).")
    if "precip_mm" in df and df["precip_mm"].notna().any():
        daily = df.set_index("date")
        wet = daily[daily["precip_mm"] > 0]["late"].astype(float)
        dry = daily[daily["precip_mm"] == 0]["late"].astype(float)
        if len(wet) and len(dry):
            diff, lo, hi = bootstrap_diff(wet, dry)
            out.append(f"- Hours with precipitation vs dry hours: late share differs by "
                       f"**{diff * 100:+.1f} pp** (95% day-level bootstrap CI {lo * 100:+.1f} to {hi * 100:+.1f}).")
    month = pd.to_datetime(df["date"].astype(str)).dt.month
    season = pd.Series(np.where(month.isin([6, 7, 8]), "summer (Jun–Aug)", "autumn (Nov–Dec)"), index=df.index)
    if season.nunique() > 1:
        ss = punctuality(df.assign(season=season), "season")
        out.append("- By season: " + "; ".join(
            f"{k} **{r.on_time_pct:.1f}%** on time, {r.late_pct:.1f}% late" for k, r in ss.iterrows()) + ".")
    svc = punctuality(df, "service")
    out.append("- City vs regional lines: " + "; ".join(
        f"{k} **{r.on_time_pct:.1f}%** on time, {r.late_pct:.1f}% late (median {r.median_delay_min:.1f} min)"
        for k, r in svc.iterrows()) + ".")
    if "is_snowy" in df:
        # Compare within the snow season only: summer hours are snow-free *and*
        # more punctual for other reasons (light, temperature), which would
        # inflate a naive snowy-vs-other comparison. The model controls for this.
        winter = pd.to_datetime(df["date"].astype(str)).dt.month.isin([11, 12, 1, 2, 3]).values
        daily = df[winter].set_index("date")
        snow = daily[daily["is_snowy"] == True]["late"].astype(float)  # noqa: E712
        other = daily[(daily["is_snowy"] == False) & daily["temp_c"].notna()]["late"].astype(float)  # noqa: E712
        if snow.index.nunique() >= 3:
            diff, lo, hi = bootstrap_diff(snow, other)
            out.append(f"- Snowfall hours vs other Nov–Dec hours: late share differs by **{diff * 100:+.1f} pp** "
                       f"(95% CI {lo * 100:+.1f} to {hi * 100:+.1f}; {snow.index.nunique()} days with snowfall).")
    prop = _propagation(df)["mean"]
    peak = prop.idxmax()
    out.append(f"- Delay builds along the route, from a mean of **{prop.iloc[0]:.1f} min** at the start of a "
               f"trip to **{prop.max():.1f} min** around {peak}–{peak + 10}% of the way, then falls to "
               f"**{prop.iloc[-1]:.1f} min** over the final stretch, consistent with recovery time built "
               f"into the end of the timetable.")
    out += ["", "## Punctuality by line", "",
            lines.round(1).to_markdown() if len(lines) else "_not enough data_"]
    return "\n".join(out) + "\n"

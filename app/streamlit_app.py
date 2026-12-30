"""Is UL late? Interactive dashboard.  Run: streamlit run app/streamlit_app.py"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Is UL late?", page_icon="🚌", layout="wide")


@st.cache_data
def load():
    return pd.read_parquet(HERE / "summary.parquet"), pd.read_parquet(HERE / "stops.parquet")


agg, stops = load()
agg["date"] = pd.to_datetime(agg["date"])

st.title("🚌 Is UL late?")
st.caption("Punctuality of Uppsala's UL buses: 12.8 million departures (Jun–Aug and Nov–Dec 2026) from "
           "Trafiklab's historical real-time feed, joined with SMHI weather. "
           "On time = no more than 1 min early or 3 min late.")

with st.sidebar:
    lines = sorted(agg["route_short_name"].dropna().unique(), key=lambda x: (len(str(x)), str(x)))
    pick = st.multiselect("Lines", lines, help="Leave empty for all lines")
    season = st.radio("Season", ["All", "Summer (Jun–Aug)", "Autumn (Nov–Dec)"])
    day_type = st.radio("Days", ["All", "Weekdays", "Weekends"], horizontal=True)
    d0, d1 = agg["date"].min().date(), agg["date"].max().date()
    rng = st.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)

f = agg
if pick:
    f = f[f["route_short_name"].isin(pick)]
if season != "All":
    summer = f["date"].dt.month.isin([6, 7, 8])
    f = f[summer] if season.startswith("Summer") else f[~summer]
if day_type != "All":
    f = f[f["is_weekend"] == (day_type == "Weekends")]
if isinstance(rng, tuple) and len(rng) == 2:
    f = f[(f["date"].dt.date >= rng[0]) & (f["date"].dt.date <= rng[1])]

if f.empty:
    st.warning("No departures match these filters.")
    st.stop()

n = f["n"].sum()
c = st.columns(4)
c[0].metric("Departures analysed", f"{n:,}")
c[1].metric("On time", f"{f['on_time'].sum() / n:.1%}")
c[2].metric("More than 3 min late", f"{f['late'].sum() / n:.1%}")
c[3].metric("Average delay", f"{f['delay_sum'].sum() / n:.1f} min")

left, right = st.columns(2)
by_hour = f.groupby("hour")[["n", "late"]].sum()
by_hour["late_pct"] = by_hour["late"] / by_hour["n"] * 100
left.plotly_chart(px.line(by_hour.reset_index(), x="hour", y="late_pct", markers=True,
                          labels={"late_pct": "% late", "hour": "hour of day"},
                          title="Late departures by hour"), width="stretch")

daily = f.groupby("date")[["n", "late"]].sum()
daily["late_pct"] = daily["late"] / daily["n"] * 100
right.plotly_chart(px.bar(daily.reset_index(), x="date", y="late_pct",
                          labels={"late_pct": "% late"}, title="Late departures per day"),
                   width="stretch")

by_line = f.groupby("route_short_name")[["n", "late"]].sum()
by_line = by_line[by_line["n"] >= 500]
by_line["late_pct"] = by_line["late"] / by_line["n"] * 100
by_line = by_line.sort_values("late_pct", ascending=False).head(20).reset_index()
by_line["route_short_name"] = by_line["route_short_name"].astype(str)
fig = px.bar(by_line, x="route_short_name", y="late_pct",
             labels={"late_pct": "% late", "route_short_name": "line"},
             title="Least punctual lines (min. 500 departures)")
fig.update_xaxes(type="category")
st.plotly_chart(fig, width="stretch")

st.subheader("Where are buses late?")
s = stops.assign(late_pct=stops["late_pct"] * 100)
st.plotly_chart(px.scatter_map(s, lat="lat", lon="lon", color="late_pct", size="n",
                                  hover_name="stop_name", color_continuous_scale="OrRd",
                                  zoom=11, height=550, map_style="carto-positron",
                                  labels={"late_pct": "% late"}),
                width="stretch")

"""Interactive maps: streamlit run app.py"""

import base64
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from trafficflow.bengaluru import (
    both_directions,
    load_quarter,
    load_wards,
    split_by_pair,
    usable_pairs,
)
from trafficflow.delhi import DELHI_START, HOLIDAYS, load_wide
from trafficflow.download import download_bengaluru
from trafficflow.maps import keep_left, ramp_colors, ward_polygons
from trafficflow.sparse_models import ConformalRange, WardGraphNetwork

ROOT = Path(__file__).parent
DATA = ROOT / "data"
QUARTER = "2018-4"
REPO = "https://github.com/abhishek-k11/Traffic-Flow-Prediction"

st.set_page_config(page_title="Traffic prediction for Indian cities", layout="wide")


# Map views: centre, zoom, and how far (in degrees) roads are included. None means all roads.
AREAS = {
    "Whole area": (28.565, 77.21, 10.95, None),
    "Central": (28.614, 77.215, 13.2, 0.022),
    "South": (28.530, 77.215, 12.6, 0.030),
    "East of the Yamuna": (28.618, 77.293, 13.0, 0.025),
}


@st.cache_resource(show_spinner="Loading Delhi roads...")
def delhi():
    wide = load_wide(ROOT / "datasets" / "delhi_wide.npz")
    with np.load(ROOT / "results" / "delhi_map_forecast.npz") as archive:
        forecast, first = archive["forecast"].astype(float), int(archive["first_day"])
    counts = wide.data.counts
    days, hours, _ = forecast.shape
    actual = np.stack([counts[(first + d) * 24 : (first + d) * 24 + hours] for d in range(days)])
    return wide.names, keep_left(wide.lines).round(5), forecast, actual, first


@st.cache_resource(show_spinner="Loading Bengaluru wards (the first start downloads 30 MB)...")
def bengaluru():
    download_bengaluru(DATA, [QUARTER])
    path = DATA / "bengaluru" / "wards.json"
    return load_wards(path), load_quarter(QUARTER, DATA), ward_polygons(path)


@st.cache_resource(show_spinner="Training on the chosen share of ward pairs...", max_entries=3)
def train(observed: float):
    wards, minutes, _ = bengaluru()
    pairs, _ = split_by_pair(usable_pairs(minutes), observed, np.random.default_rng(0))
    model = ConformalRange(WardGraphNetwork(wards)).fit(pairs, minutes)
    return model, {tuple(p) for p in both_directions(pairs).tolist()}


def legend(low: str, high: str):
    st.markdown(
        f"<div style='display:flex;gap:.6rem;align-items:center;font-size:.85rem'>{low}"
        "<span style='width:160px;height:10px;border-radius:5px;background:"
        "linear-gradient(90deg,#dcebfb,#257de0,#0b2f5c)'></span>"
        f"{high}</div>",
        unsafe_allow_html=True,
    )


def delhi_page():
    names, lines, forecast, actual, first = delhi()
    dates = [DELHI_START + timedelta(days=first + d) for d in range(len(forecast))]

    def day_label(d):
        holiday = f" ({HOLIDAYS[dates[d]]})" if dates[d] in HOLIDAYS else ""
        return f"{dates[d]:%A} {dates[d].day} {dates[d]:%B}{holiday}"

    st.write(
        f"Hourly GPS vehicle counts on {len(names):,} road segments in central, south and inner "
        "east Delhi, August 2024. Each forecast was made one hour earlier by the network trained "
        "on California and then on 10 days of Delhi."
    )
    area = st.segmented_control("Area", list(AREAS), default="Whole area") or "Whole area"
    latitude, longitude, zoom, reach = AREAS[area]
    if reach:
        middle_lon, middle_lat = lines[:, [0, 2]].mean(1), lines[:, [1, 3]].mean(1)
        near = (abs(middle_lat - latitude) < reach) & (abs(middle_lon - longitude) < reach * 1.6)
        names, lines, forecast, actual = (
            names[near], lines[near], forecast[..., near], actual[..., near]
        )  # fmt: skip
    left, middle, right = st.columns(3)
    day = left.selectbox("Day", range(len(dates)), format_func=day_label)
    hour = middle.slider("Hour", 0, forecast.shape[1] - 1, 18, format="%d:00")
    show = right.selectbox("Colour roads by", ["Forecast", "Actual", "Forecast error"])

    f, a = forecast[day, hour], actual[day, hour]
    error = np.abs(f - a)
    one, two, three = st.columns(3)
    one.metric("Forecast, all roads added", f"{f.sum():,.0f}")
    two.metric("Actual, all roads added", f"{a.sum():,.0f}")
    three.metric("Road-level error, share of traffic", f"{error.sum() / a.sum():.0%}")

    values = {"Forecast": f, "Actual": a, "Forecast error": error}[show]
    top = float(np.quantile(error if show == "Forecast error" else actual, 0.98))
    thin = 2 if reach else 0.8  # thousands of roads need thinner lines
    roads = pd.DataFrame(
        {
            "name": names,
            "start": lines[:, :2].tolist(),
            "end": lines[:, 2:].tolist(),
            "color": ramp_colors(values, 0, top),
            "width": (thin + 3 * thin * np.sqrt(np.clip(values / top, 0, 1))).round(1),
            "forecast": f.astype(int),
            "actual": a.astype(int),
        }
    )
    layer = pdk.Layer(
        "LineLayer",
        roads,
        get_source_position="start",
        get_target_position="end",
        get_color="color",
        get_width="width",
        pickable=True,
        auto_highlight=True,
    )
    st.pydeck_chart(
        pdk.Deck(
            [layer],
            initial_view_state=pdk.ViewState(latitude=latitude, longitude=longitude, zoom=zoom),
            map_style="light",
            tooltip={"text": "{name}\nForecast: {forecast}\nActual: {actual}"},
        ),
        height=560,
    )
    legend("0", f"{top:,.0f} or more vehicles an hour")

    st.subheader("The whole day")
    totals = pd.DataFrame({"Forecast": forecast[day].sum(1), "Actual": actual[day].sum(1)})
    st.line_chart(
        totals, x_label="Hour of day", y_label="All roads added", color=["#257de0", "#8a8a8a"]
    )
    st.caption(
        "Counts cover vehicles that share GPS data, not all traffic. "
        "A vehicle is counted once on every segment it uses. Data: New Delhi Traffic Probe & "
        "Analytics 2024 by Ryan Madhuwala and Parv Mittal, CC BY 4.0."
    )


def bengaluru_page():
    wards, minutes, polygons = bengaluru()
    st.write("Travel time between wards, October to December 2018, from Uber trips.")
    ids, name = range(len(wards.names)), lambda i: wards.names[i]
    one, two, three, four = st.columns(4)
    start = one.selectbox("From", ids, index=wards.names.index("Hudi"), format_func=name)
    end = two.selectbox("To", ids, index=wards.names.index("Devasandra"), format_func=name)
    hour = three.slider("Leaving at", 0, 23, 18, format="%d:00")
    percent = four.select_slider(
        "Ward pairs the model learns from",
        [1, 2, 5, 10, 20, 40, 80],
        value=10,
        format_func=lambda p: f"{p}%",
    )
    model, used = train(percent / 100)

    others = np.array([w for w in ids if w != start])
    estimate = np.full(len(wards.names), np.nan)
    trips = np.stack([np.full(len(others), start), others], axis=1)
    estimate[others] = model.predict(trips)[:, hour]
    measured = minutes[start, :, hour]
    top = float(np.nanquantile(estimate, 0.98))
    colors = ramp_colors(estimate, 0, top)
    colors[start] = [244, 114, 48]
    text = lambda v: f"{v:.0f} min" if np.isfinite(v) else "no data"  # noqa: E731
    shapes = pd.DataFrame(
        [
            {
                "outline": p["outline"],
                "name": wards.names[p["ward"]],
                "color": colors[p["ward"]],
                "estimate": "start" if p["ward"] == start else text(estimate[p["ward"]]),
                "measured": "start" if p["ward"] == start else text(measured[p["ward"]]),
            }
            for p in polygons
        ]
    )
    layer = pdk.Layer(
        "PolygonLayer",
        shapes,
        get_polygon="outline",
        get_fill_color="color",
        get_line_color=[255, 255, 255],
        line_width_min_pixels=1,
        opacity=0.75,
        pickable=True,
        auto_highlight=True,
    )
    st.pydeck_chart(
        pdk.Deck(
            [layer],
            initial_view_state=pdk.ViewState(latitude=12.975, longitude=77.595, zoom=10),
            map_style="light",
            tooltip={"text": "{name}\nEstimate: {estimate}\nMeasured: {measured}"},
        ),
        height=520,
    )
    legend("0", f"{top:.0f} minutes or more from {wards.names[start]} (orange)")

    if start == end:
        st.info("Choose two different wards to see the trip through the day.")
        return
    st.subheader(f"{wards.names[start]} to {wards.names[end]}")
    trip = np.array([[start, end]])
    line = model.predict(trip)[0]
    low, high = (bound[0] for bound in model.predict_range(trip))
    actual = minutes[start, end]
    a, b, c = st.columns(3)
    a.metric("Estimate", f"{line[hour]:.0f} min")
    b.metric("90% range", f"{low[hour]:.0f}–{high[hour]:.0f} min")
    c.metric("Measured", f"{actual[hour]:.0f} min" if np.isfinite(actual[hour]) else "No data")
    st.line_chart(
        pd.DataFrame({"Estimate": line, "Low": low, "High": high, "Measured": actual}),
        x_label="Hour of day",
        y_label="Minutes",
        color=["#257de0", "#a9cdf5", "#a9cdf5", "#f47230"],
    )
    if (start, end) in used:
        st.caption("This pair was among the data given to the model, so a close match is expected.")
    else:
        st.caption("The model never saw this pair, in either direction.")


def findings_page():
    st.markdown(
        """
- **A free, ready-made model forecasts Delhi best.** With 2 days of data, Chronos-3 does about as
  well as the custom models do with 10.
- **A few roads are enough for training, if they are spread out.** 100 roads across Delhi work
  better than 988 roads from one area.
- **Measuring 10% of Bengaluru's ward pairs is enough** to estimate the rest to within 2.5 minutes
  on average.
- **Old data keeps its value.** Year-old travel times plus a 1% refresh are about as good as
  measuring 20–40% of pairs again.
- **What did not help:** road connections, marking festivals as weekends, and rainfall.
"""
    )
    figures = ROOT / "results" / "figures"
    left, right = st.columns(2)
    left.image(str(figures / "delhi_history.png"))
    right.image(str(figures / "bengaluru_scarcity.png"))
    st.markdown(f"Methods, limitations and code: [GitHub]({REPO}). By **Abhishek Kumar**.")


def watermark():
    """Author's logo in the corner of every page. It opens asterwoin.com in a new tab."""
    logo = base64.b64encode((ROOT / "assets" / "asterwoin.svg").read_bytes()).decode()
    st.html(
        f"""
        <style>
        .author {{position:fixed; left:16px; bottom:16px; z-index:1000; display:flex;
            align-items:center; gap:8px; padding:6px 12px 6px 8px; border-radius:10px;
            background:rgba(255,255,255,.92); border:1px solid #d9d2f7; font-size:.8rem;
            font-weight:600; color:#1d1640 !important; text-decoration:none !important}}
        @media (max-width: 640px) {{ /* on phones only the logo, to keep the controls free */
            .author {{left:auto; right:8px; bottom:8px; padding:6px}}
            .author span {{display:none}}
        }}
        </style>
        <a class="author" href="https://asterwoin.com/" target="_blank" rel="noopener"
           title="Abhishek Kumar, asterwoin.com" aria-label="Abhishek Kumar, asterwoin.com">
        <img src="data:image/svg+xml;base64,{logo}" width="22" height="22" alt="">
        <span>Abhishek Kumar</span></a>
        """
    )


watermark()
st.title("Traffic prediction for Indian cities")
pages = {
    "Delhi traffic": delhi_page,
    "Bengaluru travel times": bengaluru_page,
    "Findings": findings_page,
}
choice = st.segmented_control(
    "Page", list(pages), default="Delhi traffic", label_visibility="collapsed"
)
pages[choice or "Delhi traffic"]()

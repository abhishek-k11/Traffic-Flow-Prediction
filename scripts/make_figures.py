"""Draw the README figures from results/*.json."""

import json
from datetime import timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
from PIL import Image, ImageDraw, ImageFont

from trafficflow.baselines import targets
from trafficflow.bengaluru import load_wards
from trafficflow.data import WindowLoader, load_pems08, split_origins, timestamp
from trafficflow.delhi import DELHI_DAYS, DELHI_START, HOLIDAYS
from trafficflow.models import load_checkpoint
from trafficflow.training import predict

OUT = Path("results/figures")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#dcebfb", "#257de0", "#0b2f5c"])

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": "#bbbbbb",
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "figure.dpi": 150,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlesize": 12,
    }
)


def credit(path):
    """Add a strip under the figure with the author's logo and name."""
    figure, logo = Image.open(path).convert("RGB"), Image.open("assets/asterwoin.png")
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 16)
    text, height = "Abhishek Kumar · asterwoin.com", 34
    out = Image.new("RGB", (figure.width, figure.height + height), "white")
    out.paste(figure, (0, 0))
    draw = ImageDraw.Draw(out)
    left = out.width - round(draw.textlength(text, font=font)) - 14
    middle = figure.height + height // 2 - 4
    draw.text((left, middle), text, font=font, fill=MUTED, anchor="lm")
    logo = logo.resize((24, 24), Image.Resampling.LANCZOS)
    out.paste(logo, (left - 29, middle - 12), logo)
    out.save(path)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    credit(OUT / name)


def scarcity(results):
    series = [
        ("distance", "Distance only", MAGENTA, "D"),
        ("nearest_trips", "Nearest trips", YELLOW, "^"),
        ("gradient_boosting", "Gradient boosting", AQUA, "s"),
        ("ward_network", "Ward network, no graph", ORANGE, "o"),
        ("ward_graph_network", "Ward graph network", BLUE, "o"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for key, label, color, marker in series:
        runs = results["scarcity"]["models"][key]
        x = [float(k) * 100 for k in runs]
        ax.errorbar(
            x,
            [r["mae"]["mean"] for r in runs.values()],
            yerr=[r["mae"]["std"] for r in runs.values()],
            color=color,
            marker=marker,
            linewidth=2,
            markersize=7,
            capsize=3,
            elinewidth=1,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 40, 80], ["1%", "2%", "5%", "10%", "20%", "40%", "80%"])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Share of Bengaluru ward pairs with data (log scale)")
    ax.set_ylabel("Mean absolute error, minutes")
    ax.set_title("Error on ward pairs the model never saw")
    ax.legend(loc="lower left", ncols=2)
    save(fig, "bengaluru_scarcity.png")


def staleness(results):
    rows = results["staleness"]["rows"][::-1]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for key, label, color in [
        ("raw", "Old reading as is", ORANGE),
        ("adjusted", "Rescaled using 1% fresh data", BLUE),
    ]:
        ax.plot(
            x,
            [r[key]["mae"]["mean"] for r in rows],
            color=color,
            marker="o",
            linewidth=2,
            markersize=7,
            label=label,
        )
    ax.set_xticks(x, [f"Q{r['quarter'][-1]}\n{r['quarter'][:4]}" for r in rows])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Quarter the old reading comes from")
    ax.set_ylabel("Mean absolute error, minutes")
    ax.set_title("Error when old data stands in for Q4 2018")
    ax.legend(loc="lower left")
    save(fig, "bengaluru_staleness.png")


def congestion_map(results, wards):
    ratios = results["congestion"]["evening_ratio_by_ward"]
    fig, (ax, side) = plt.subplots(1, 2, figsize=(11, 5.4), width_ratios=[1.15, 1])
    patches, values = [], []
    for ratio, rings in zip(ratios, wards.polygons):
        for ring in rings:
            if ratio is None:
                ax.add_patch(Polygon(ring, facecolor="#eeeeee", edgecolor="white", linewidth=0.5))
            else:
                patches.append(Polygon(ring))
                values.append(ratio)
    shapes = PatchCollection(patches, cmap=SEQUENTIAL, edgecolor="white", linewidth=0.5)
    shapes.set_array(values)
    ax.add_collection(shapes)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Trips leaving each ward at 6 pm")
    bar = fig.colorbar(shapes, ax=ax, shrink=0.6, pad=0.02, format="%.1f×")
    bar.set_label("Travel time compared with 2–4 am")
    bar.outline.set_visible(False)
    if any(r is None for r in ratios):
        ax.text(
            0,
            -0.03,
            "Grey: too few trips with data at every hour",
            transform=ax.transAxes,
            color=MUTED,
            fontsize=9,
        )

    hourly = results["congestion"]["ratio_by_hour"]
    side.plot(range(24), hourly, color=BLUE, linewidth=2)
    for hour in (max(range(5, 13), key=lambda h: hourly[h]), int(np.argmax(hourly))):
        side.plot(hour, hourly[hour], "o", color=BLUE, markersize=8)
        side.annotate(
            f"{hour}:00, {hourly[hour]:.1f}×",
            (hour, hourly[hour]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=INK,
        )
    side.set_xticks(range(0, 24, 4), [f"{h}:00" for h in range(0, 24, 4)])
    side.set_ylim(0, max(hourly) * 1.15)
    side.set_xlabel("Hour of day")
    side.set_title("Median travel time compared with 2–4 am")
    save(fig, "bengaluru_congestion.png")


def bengaluru_trend(results):
    minutes, ratio = results["typical_minutes"], results["evening_ratio"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(minutes))
    for ax, values, title, digits in [
        (axes[0], minutes, "Typical trip, minutes", 1),
        (axes[1], ratio, "6 pm travel time compared with 2–4 am", 2),
    ]:
        y = list(values.values())
        ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=6)
        for i in (int(np.argmax(y)), len(y) - 1):
            ax.annotate(
                f"{y[i]:.{digits}f}", (x[i], y[i]), xytext=(0, 9), textcoords="offset points",
                ha="center", color=INK,
            )  # fmt: skip
        ax.set_xticks(x[::2], [f"Q{q[-1]}\n{q[:4]}" for q in list(values)[::2]])
        ax.set_ylim(0, max(y) * 1.2)
        ax.set_title(title)
    save(fig, "bengaluru_trend.png")


def delhi_history(history, title, name):
    series = [
        ("boosting", "Gradient boosting, Delhi only", MAGENTA, "D"),
        ("hourly_profile", "Average by hour", YELLOW, "^"),
        ("chronos", "Chronos-3, ready-made", AQUA, "s"),
        ("california_only", "Network, California only", ORANGE, "o"),
        ("california_then_delhi", "Network, California then Delhi", BLUE, "o"),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = [int(k) for k in history]
    for key, label, color, marker in series:
        y = [r[key]["wape"] for r in history.values()]
        ax.plot(x, y, color=color, marker=marker, linewidth=2, markersize=7, label=label)
    ax.set_xticks(x)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Days of Delhi data available")
    ax.set_ylabel("Error, % of traffic")
    ax.set_title(title)
    ax.legend(loc="lower left", ncols=2)
    save(fig, name)


def delhi_few_roads(results):
    """Error on roads never used in training, against the number of training roads."""
    scores = results["few_roads"]["wape_by_day"]
    budgets = [k for k in scores if k.isdigit()]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for key, label, color, marker, one_area_x in [
        ("boosting", "Gradient boosting, Delhi only", MAGENTA, "D", 1060),
        ("california_then_delhi", "Network, California then Delhi", BLUE, "o", 920),
    ]:
        x = [int(k) for k in budgets] + [results["few_roads"]["pool_roads"]]
        y = [np.mean(scores[k][key]) for k in [*budgets, "all"]]
        ax.plot(x, y, color=color, marker=marker, linewidth=2, markersize=7, label=label)
        ax.plot(one_area_x, np.mean(scores["one_area"][key]), marker="*", color=color,
                markersize=15, markeredgecolor="white", linestyle="none",
                label="Same, roads all from one area")  # fmt: skip
    none = np.mean(scores["none"]["california_then_delhi"])
    ax.axhline(none, color=ORANGE, linewidth=2, linestyle="--", label="Network, California only")
    ax.set_xscale("log")
    ax.set_xticks([10, 100, 1000, 10_000], ["10", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_ylim(15, 20)  # does not start at zero, so the differences can be seen
    ax.set_yticks(range(15, 21))
    ax.set_xlabel("Delhi roads used for training (log scale)")
    ax.set_ylabel("Error on other roads, % of traffic (axis starts at 15)")
    ax.set_title("Error on roads the model never saw")
    ax.legend(loc="upper right", ncols=2)
    save(fig, "delhi_few_roads.png")


def delhi_total(results):
    example, days = results["example_total"], results["test_days"]
    actual = np.array(example["actual"]).reshape(days, -1) / 1e6
    forecast = np.array(example["forecast"]).reshape(days, -1) / 1e6
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for day in range(days):
        x = day * 24 + np.arange(actual.shape[1])
        names = ("Actual", "Forecast one hour earlier") if day == 0 else (None, None)
        ax.plot(x, actual[day], color="#a8a8a8", linewidth=3, label=names[0])
        ax.plot(x, forecast[day], color=BLUE, linewidth=1.8, label=names[1])
    first = DELHI_START + timedelta(days=DELHI_DAYS - days)
    dates = [first + timedelta(days=d) for d in range(days)]
    ticks = [
        f"{d:%a}\n{d.day} {d:%b}" + (f"\n{HOLIDAYS[d]}" if d in HOLIDAYS else "") for d in dates
    ]
    ax.set_xticks(np.arange(days) * 24 + 11, ticks)
    ax.set_ylim(0, actual.max() * 1.25)
    ax.set_ylabel("Hourly counts, millions")
    ax.set_title(f"Delhi, all {results['roads']:,} road segments, August 2024")
    ax.legend(loc="upper left", ncols=2)
    save(fig, "delhi_forecast.png")


def pems_horizon(results):
    series = [
        ("historical_average", "Historical average", MAGENTA),
        ("last_value", "Last value", YELLOW),
        ("gru", "GRU", AQUA),
        ("stnet_nograph", "Network, no graph", ORANGE),
        ("stgraphnet", "STGraphNet", BLUE),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    minutes = np.arange(1, 13) * 5
    for key, label, color in series:
        if key in results:
            ax.plot(
                minutes,
                [s["mae"] for s in results[key]["by_step"]],
                color=color,
                linewidth=2,
                marker="o",
                markersize=5,
                label=label,
            )
    ax.set_xticks(minutes[1::2])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Minutes ahead")
    ax.set_ylabel("MAE, vehicles per 5 min")
    ax.set_title("PEMS08 test error by forecast distance")
    ax.legend(loc="lower left", ncols=2)
    save(fig, "pems08_horizon.png")


def pems_forecast():
    data = load_pems08()
    test = split_origins(len(data.flow))["test"]
    first = test[np.flatnonzero(data.time_of_day[test] == 287)[0]]  # midnight before day 1
    chosen = np.arange(first - 11, first + 2 * 288 - 11)  # each forecast lands 60 min later
    model = load_checkpoint("checkpoints/stgraphnet_seed0.pt")
    pred = predict(model, WindowLoader(data, chosen, 256))[:, -1]
    true = targets(data, chosen)[:, -1]
    # The sensor whose test error is the median one: neither the best case nor the worst.
    sensor = int(np.argsort(np.abs(pred - true).mean(0))[data.num_sensors // 2])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(chosen)) / 12
    ax.plot(x, true[:, sensor], color="#a8a8a8", linewidth=1.5, label="Actual")
    ax.plot(x, pred[:, sensor], color=BLUE, linewidth=2, label="Predicted 60 min earlier")
    ax.set_xticks(range(0, 49, 6), [f"{h % 24}:00" for h in range(0, 49, 6)])
    ax.set_ylim(0, true[:, sensor].max() * 1.2)
    ax.set_ylabel("Vehicles per 5 min")
    day = timestamp(chosen[0] + 12)
    ax.set_title(f"Sensor {sensor}, two test days from {day:%A} {day.day} {day:%B %Y}")
    ax.legend(loc="upper left", ncols=2)
    save(fig, "pems08_forecast.png")


if __name__ == "__main__":
    bengaluru = json.loads(Path("results/bengaluru.json").read_text())
    scarcity(bengaluru)
    staleness(bengaluru)
    congestion_map(bengaluru, load_wards("data/bengaluru/wards.json"))
    bengaluru_trend(json.loads(Path("results/bengaluru_trend.json").read_text(encoding="utf-8")))
    delhi = json.loads(Path("results/delhi_wide.json").read_text())
    history = {days: groups["sample"] for days, groups in delhi["history"].items()}
    chronos = json.loads(Path("results/delhi_wide_chronos.json").read_text())
    for days, row in chronos["history"].items():
        history[days].update(row)
    delhi_history(
        history, "Delhi, 1,000 random roads: error over the next 1–3 hours", "delhi_history.png"
    )
    delhi_few_roads(delhi)
    delhi_total(delhi)
    pems_horizon(json.loads(Path("results/pems08.json").read_text()))
    pems_forecast()
    print(f"figures saved to {OUT}")

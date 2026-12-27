"""How far must training roads be spread? Writes results/delhi_spread.json.

``delhi_wide.py`` compared roads spread over the city with roads from one compact area. Here
the number of training roads is about 990 and only the number of places changes: 1, 3, 10,
30 or 100 equal compact groups at random positions (900 roads for 100 groups).
The error on each unseen road is also recorded with its distance to the nearest training road.

Same test roads, 10 test days and 10 days of history as in ``delhi_wide.py``. Progress is
saved after every day in data/delhi/spread.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from delhi_experiments import TEST_DAYS
from delhi_wide import BUDGET_HISTORY, samples
from scipy.spatial import cKDTree

from trafficflow.data import load_pems08
from trafficflow.delhi import (
    HORIZON,
    LAGS,
    boosting_forecast,
    california_hourly,
    fit_network,
    links_from_lines,
    load_wide,
    make_samples,
    network_forecast,
    road_scale,
    streams,
)
from trafficflow.stats import holm, paired_comparison

TRAINING_ROADS = 990
PLACES = (1, 3, 10, 30, 100)
DRAWS = 2  # random layouts per test day
DISTANCE_KM = (0, 0.5, 1, 2, 4, 8, 30)
MODELS = ("california_then_delhi", "boosting")


def groups_of_roads(middle, pool, places, rng):
    """``TRAINING_ROADS`` roads: the nearest unused ones around ``places`` random centres."""
    chosen = np.zeros(len(middle), dtype=bool)
    for centre in rng.choice(pool, places, replace=False):
        free = pool[~chosen[pool]]
        distance = np.hypot(*(middle[free] - middle[centre]).T)
        chosen[free[np.argsort(distance)[: TRAINING_ROADS // places]]] = True
    return np.flatnonzero(chosen)


def run_day(wide, pretrained, seed, middle, pool, test_roads, label):
    data = wide.data
    test_start = (data.hours // 24 - TEST_DAYS + seed) * 24
    first = test_start - BUDGET_HISTORY * 24
    scale = road_scale(data.counts[first:test_start])
    origins = np.arange(first + LAGS - 1, test_start - HORIZON)
    test = np.arange(test_start - 1, test_start + 24 - HORIZON)
    x_test, _ = samples(data, scale, test_roads, test)
    actual = data.counts[test[:, None] + np.arange(1, HORIZON + 1)][..., test_roads]
    out = {"actual": actual.sum((0, 1))}
    for places in PLACES:
        for draw in range(DRAWS):
            rng = np.random.default_rng([300, seed, places, draw])
            train = groups_of_roads(middle, pool, places, rng)
            x, y = samples(data, scale, train, origins)
            tuned = fit_network(x, y, scale[train], seed, pretrained, lr=5e-4)
            forecasts = {
                "california_then_delhi": network_forecast(tuned, x_test, scale[test_roads]),
                "boosting": boosting_forecast(x, y, scale[train], x_test, seed, scale[test_roads]),
            }
            key = f"{places}_{draw}"
            for model, forecast in forecasts.items():
                out[f"{model}_{key}"] = np.abs(forecast - actual).sum((0, 1))
            out[f"distance_{key}"] = cKDTree(middle[train]).query(middle[test_roads])[0]
            out[f"streams_{key}"] = np.array(len(np.unique(label[train])))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, default=Path("results/delhi_spread.json"))
    args = parser.parse_args()
    cache = Path(args.data_dir) / "delhi" / "spread"
    cache.mkdir(parents=True, exist_ok=True)

    wide, california = load_wide(), california_hourly(load_pems08(args.data_dir))
    source_scale = road_scale(california.counts)
    source = make_samples(california, np.arange(LAGS - 1, california.hours - HORIZON), source_scale)
    # The same held-out streams and test roads as in delhi_wide.py.
    label = streams(links_from_lines(wide.lines), len(wide.segments))
    held_out = np.random.default_rng(0).random(label.max() + 1) < 0.3
    with np.load(Path(args.data_dir) / "delhi" / "counts.npz") as archive:
        central = wide.index_of(archive["segments"])
    test_roads = np.flatnonzero(held_out[label] & ~np.isin(label, label[central]))
    pool = np.flatnonzero(~held_out[label])
    middle = (wide.lines[:, :2] + wide.lines[:, 2:]) / 2 * [97.8, 110.9]  # kilometres

    days = []
    for seed in range(TEST_DAYS):
        path, start = cache / f"day{seed}.npz", time.time()
        if not path.exists():
            pretrained = fit_network(*source, source_scale, seed)
            np.savez_compressed(
                path, **run_day(wide, pretrained, seed, middle, pool, test_roads, label)
            )
        with np.load(path) as saved:
            days.append({k: saved[k] for k in saved.files})
        print(f"test day {seed + 1}: {time.time() - start:.0f}s", flush=True)

    results = {"training_roads": TRAINING_ROADS, "test_roads": len(test_roads), "places": {}}
    by_day = {}
    for places in PLACES:
        keys = [f"{places}_{draw}" for draw in range(DRAWS)]
        row = {"streams": float(np.mean([d[f"streams_{k}"] for d in days for k in keys]))}
        row["median_distance_km"] = float(
            np.median([d[f"distance_{k}"] for d in days for k in keys])
        )
        for model in MODELS:
            wape = [
                np.mean([d[f"{model}_{k}"].sum() / d["actual"].sum() * 100 for k in keys])
                for d in days
            ]
            by_day[model, places] = np.array(wape)
            row[model] = {"wape": float(np.mean(wape)), "wape_by_day": [float(v) for v in wape]}
        results["places"][str(places)] = row
        print(
            f"{places:3d} places: network {row[MODELS[0]]['wape']:.2f}%  "
            f"boosting {row[MODELS[1]]['wape']:.2f}%  streams {row['streams']:.0f}  "
            f"median distance {row['median_distance_km']:.2f} km"
        )

    tests = []
    for model in MODELS:
        for places in PLACES[1:]:
            row = {"model": model, "first": places, "second": 1}
            tests.append(row | paired_comparison(by_day[model, places], by_day[model, 1]))
    for row, adjusted in zip(tests, holm([t["p_value"] for t in tests])):
        row["p_adjusted"] = adjusted
    results["comparisons"] = tests

    # One place against 100 places on the very same roads and days, by distance from that place.
    results["by_distance"] = []
    for low, high in zip(DISTANCE_KM, DISTANCE_KM[1:]):
        row = {"from_km": low, "to_km": high}
        for model in MODELS:
            one = spread = actual = 0.0
            for d in days:
                for draw in range(DRAWS):
                    near = (d[f"distance_1_{draw}"] >= low) & (d[f"distance_1_{draw}"] < high)
                    one += d[f"{model}_1_{draw}"][near].sum()
                    spread += d[f"{model}_100_{draw}"][near].sum()
                    actual += d["actual"][near].sum()
            row[model] = {"one_place": one / actual * 100, "hundred_places": spread / actual * 100}
        results["by_distance"].append(row)
    args.out.write_text(json.dumps(results, indent=1, default=float))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

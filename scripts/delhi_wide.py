"""Repeat the Delhi study on every road in the data. Writes results/delhi_wide.json.

The area is 25 times larger than central Delhi: 24,938 segments over central, south and
inner east Delhi. Two questions:

1. Do the central Delhi results hold? Same methods, same 10 test days, same history lengths.
2. How many roads are needed for training? Models are trained on a few roads and tested on
   others they never saw: far from central Delhi, and on different streams of traffic.

The unseen roads still need their own last days of counts as input. What is transferred is
the model, not the measurements.

Errors are saved per road in data/delhi/wide, so the script can be stopped and restarted.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from delhi_experiments import HISTORY_DAYS, TEST_DAYS, forecast_day

from trafficflow.data import load_pems08
from trafficflow.delhi import (
    HORIZON,
    LAGS,
    HourlyCounts,
    boosting_forecast,
    california_hourly,
    fit_network,
    links_from_lines,
    load_delhi,
    load_wide,
    make_samples,
    network_forecast,
    road_scale,
    streams,
)
from trafficflow.stats import holm, paired_comparison

SAMPLE_ROADS = 1000  # Chronos-3 is too slow for every road, so it gets a random sample
ROAD_BUDGETS = (10, 30, 100, 300, 1000, 3000)
BUDGET_HISTORY = 10
CLUSTERS_PER_DAY = 3  # compact areas as large as central Delhi, at random places


def sample_roads(roads: int) -> np.ndarray:
    return np.sort(np.random.default_rng(0).choice(roads, SAMPLE_ROADS, replace=False))


def wape_table(cells, roads=slice(None)):
    """WAPE per method over the chosen roads, from the saved error sums (step, road)."""
    actual = np.stack([c["actual"][:, roads] for c in cells])
    table = {}
    for name in cells[0]:
        if name != "actual":
            error = np.stack([c[name][:, roads] for c in cells])
            table[name] = {
                "wape": float(error.sum() / actual.sum() * 100),
                "wape_by_day": (error.sum((1, 2)) / actual.sum((1, 2)) * 100).tolist(),
                "wape_by_hour_ahead": (error.sum((0, 2)) / actual.sum((0, 2)) * 100).tolist(),
            }
    return table


def study(wide, pretrained, cache, groups):
    """Every method on every road. Returns the tables and the last cells, for the figures."""
    counts, first_test = wide.data.counts, wide.data.hours // 24 - TEST_DAYS
    history, one_hour = {}, []
    for days in HISTORY_DAYS:
        cells = []
        for seed in range(TEST_DAYS):
            path, start = cache / f"history{days}_day{first_test + seed}.npz", time.time()
            if not path.exists():
                out = forecast_day(wide.data, pretrained[seed], first_test + seed, days, seed)
                actual = out.pop("actual")
                sums = {name: np.abs(f - actual).sum(0) for name, f in out.items()}
                keep = {}
                if days == max(HISTORY_DAYS):
                    keep["map"] = out["california_then_delhi"][:, 0].round().astype(np.uint16)
                np.savez_compressed(path, actual=actual.sum(0), **sums, **keep)
            with np.load(path) as saved:
                cell = {name: saved[name] for name in saved.files}
            if "map" in cell:
                one_hour.append(cell.pop("map"))
            cells.append(cell)
            print(f"{days} days, test day {seed + 1}: {time.time() - start:.0f}s", flush=True)
        history[str(days)] = {name: wape_table(cells, roads) for name, roads in groups.items()}
        row = history[str(days)]["all"]
        print("  ".join(f"{n} {r['wape']:.1f}" for n, r in row.items()), flush=True)
    actual = np.stack([counts[(first_test + d) * 24 :][:22] for d in range(TEST_DAYS)])
    return history, np.stack(one_hour), actual, first_test


def samples(data, scale, chosen, times):
    part = HourlyCounts(data.counts[:, chosen], data.weekend)
    return make_samples(part, times, scale[chosen])


def few_roads(wide, pretrained, cache, central):
    """Train on a few roads, test on roads outside central Delhi in other streams."""
    data, roads = wide.data, len(wide.segments)
    label = streams(links_from_lines(wide.lines), roads)
    held_out = np.random.default_rng(0).random(label.max() + 1) < 0.3
    is_central = np.isin(np.arange(roads), central)
    # Leave out whole streams, and any stream that touches central Delhi.
    test_roads = np.flatnonzero(held_out[label] & ~np.isin(label, label[central]))
    pool = np.flatnonzero(~held_out[label])
    # Middle of each road in kilometres, to pick compact areas.
    middle = (wide.lines[:, :2] + wide.lines[:, 2:]) / 2 * [97.8, 110.9]
    first_test = data.hours // 24 - TEST_DAYS
    results = {}
    for seed in range(TEST_DAYS):
        path, start = cache / f"few_roads_day{first_test + seed}.json", time.time()
        order = np.random.default_rng(100 + seed).permutation(pool)
        chosen = {str(n): order[:n] for n in ROAD_BUDGETS}
        chosen |= {"central": np.flatnonzero(is_central), "all": pool}
        for i, centre in enumerate(
            np.random.default_rng(200 + seed).choice(pool, CLUSTERS_PER_DAY, False)
        ):
            distance = np.hypot(*(middle[pool] - middle[centre]).T)
            chosen[f"cluster {i + 1}"] = pool[np.argsort(distance)[: len(central)]]
        row = json.loads(path.read_text()) if path.exists() else {}
        missing = [name for name in chosen if name not in row]
        if missing:
            test_start = (first_test + seed) * 24
            first = test_start - BUDGET_HISTORY * 24
            scale = road_scale(data.counts[first:test_start])
            origins = np.arange(first + LAGS - 1, test_start - HORIZON)
            test = np.arange(test_start - 1, test_start + 24 - HORIZON)

            x_test, _ = samples(data, scale, test_roads, test)
            actual = data.counts[test[:, None] + np.arange(1, HORIZON + 1)][..., test_roads]
            error = np.abs(network_forecast(pretrained[seed], x_test, scale[test_roads]) - actual)
            row["none"] = {"california_then_delhi": float(error.sum() / actual.sum() * 100)}
            for name in missing:
                train_roads = chosen[name]
                x, y = samples(data, scale, train_roads, origins)
                tuned = fit_network(x, y, scale[train_roads], seed, pretrained[seed], lr=5e-4)
                forecasts = {
                    "california_then_delhi": network_forecast(tuned, x_test, scale[test_roads]),
                    "boosting": boosting_forecast(
                        x, y, scale[train_roads], x_test, seed, scale[test_roads]
                    ),
                }
                row[name] = {
                    k: float(np.abs(f - actual).sum() / actual.sum() * 100)
                    for k, f in forecasts.items()
                }
            path.write_text(json.dumps(row))
        for name, scores in row.items():
            for model, value in scores.items():
                results.setdefault(name, {}).setdefault(model, []).append(value)
        print(f"few roads, test day {seed + 1}: {time.time() - start:.0f}s", flush=True)
    clusters = [results.pop(f"cluster {i + 1}") for i in range(CLUSTERS_PER_DAY)]
    results["one_area"] = {
        model: np.mean([c[model] for c in clusters], axis=0).tolist() for model in clusters[0]
    }
    comparisons = []
    for model in ("california_then_delhi", "boosting"):
        for first, second in (("1000", "one_area"), ("1000", "central"), ("100", "one_area")):
            a, b = (np.array(results[k][model]) for k in (first, second))
            row = {"model": model, "first": first, "second": second}
            comparisons.append(row | paired_comparison(a, b))
    for row, adjusted in zip(comparisons, holm([r["p_value"] for r in comparisons])):
        row["p_adjusted"] = adjusted
    return {
        "history_days": BUDGET_HISTORY,
        "test_roads": len(test_roads),
        "pool_roads": len(pool),
        "wape_by_day": results,
        "wape": {n: {m: float(np.mean(v)) for m, v in r.items()} for n, r in results.items()},
        "one_area_runs": {m: np.stack([c[m] for c in clusters]).tolist() for m in clusters[0]},
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, default=Path("results/delhi_wide.json"))
    args = parser.parse_args()
    cache = Path(args.data_dir) / "delhi" / "wide"
    cache.mkdir(parents=True, exist_ok=True)

    wide, california = load_wide(), california_hourly(load_pems08(args.data_dir))
    source_scale = road_scale(california.counts)
    source = make_samples(california, np.arange(LAGS - 1, california.hours - HORIZON), source_scale)
    pretrained = [fit_network(*source, source_scale, seed) for seed in range(TEST_DAYS)]
    print("pre-trained on California", flush=True)

    load_delhi(args.data_dir)  # fails early with a clear message if it is not downloaded
    with np.load(Path(args.data_dir) / "delhi" / "counts.npz") as archive:
        central = wide.index_of(archive["segments"])
    roads = len(wide.segments)
    groups = {
        "all": slice(None),
        "central": central,
        "outside_central": np.setdiff1d(np.arange(roads), central),
        "sample": sample_roads(roads),
    }
    history, one_hour, actual, first_test = study(wide, pretrained, cache, groups)
    budgets = few_roads(wide, pretrained, cache, central)
    results = {
        "roads": roads,
        "test_days": TEST_DAYS,
        "history": history,
        "few_roads": budgets,
        "example_total": {
            "actual": actual.sum(2).ravel().tolist(),
            "forecast": one_hour.sum(2).ravel().tolist(),
        },
    }
    args.out.write_text(json.dumps(results, indent=1))
    np.savez_compressed(
        args.out.with_name("delhi_map_forecast.npz"), forecast=one_hour, first_day=first_test
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

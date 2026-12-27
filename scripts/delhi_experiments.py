"""Forecast Delhi traffic flow with only a few days of history. Writes results/delhi.json.

Each of the last 10 days (21-30 August 2024) is forecast in turn by models that saw only
the ``k`` days just before it. Rolling over 10 days matters: with a single test period, two
days of history could be a weekend and say nothing about weekdays.
Does pre-training on California make up for missing history?
"""

import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from trafficflow.data import load_pems08
from trafficflow.delhi import (
    HORIZON,
    LAGS,
    boosting_forecast,
    california_hourly,
    fit_network,
    hourly_profile,
    last_hour,
    load_delhi,
    make_samples,
    network_forecast,
    road_scale,
    same_hour_yesterday,
)

TEST_DAYS = 10
HISTORY_DAYS = (2, 3, 5, 7, 10)


def forecast_day(delhi, pretrained, day, days, seed):
    """All forecasts for one test day. Nothing after the day's first hour is used to fit."""
    test_start, first = day * 24, (day - days) * 24
    test = np.arange(test_start - 1, test_start + 24 - HORIZON)
    observed = np.arange(first, test_start)
    origins = np.arange(first + LAGS - 1, test_start - HORIZON)
    scale = road_scale(delhi.counts[observed])
    x, y = make_samples(delhi, origins, scale)
    x_test, _ = make_samples(delhi, test, scale)
    scratch = fit_network(x, y, scale, seed)
    tuned = fit_network(x, y, scale, seed, pretrained, lr=5e-4)
    return {
        "actual": delhi.counts[test[:, None] + np.arange(1, HORIZON + 1)],
        "last_hour": last_hour(delhi, test),
        "same_hour_yesterday": same_hour_yesterday(delhi, test),
        "hourly_profile": hourly_profile(delhi, observed, test),
        "boosting": boosting_forecast(x, y, scale, x_test, seed),
        "california_only": network_forecast(pretrained, x_test, scale),
        "delhi_only": network_forecast(scratch, x_test, scale),
        "california_then_delhi": network_forecast(tuned, x_test, scale),
    }


def summarise(cells):
    """WAPE: total absolute error as a share of total traffic, pooled over test days."""
    out = {}
    for name in cells[0]:
        if name == "actual":
            continue
        error = np.stack([np.abs(c[name] - c["actual"]) for c in cells])  # day, origin, h, road
        true = np.stack([c["actual"] for c in cells])
        out[name] = {
            "wape": float(error.sum() / true.sum() * 100),
            "mae": float(error.mean()),
            "wape_by_day": (error.sum((1, 2, 3)) / true.sum((1, 2, 3)) * 100).tolist(),
            "wape_by_hour_ahead": (error.sum((0, 1, 3)) / true.sum((0, 1, 3)) * 100).tolist(),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, default=Path("results/delhi.json"))
    parser.add_argument("--jobs", type=int, default=2, help="parallel processes")
    args = parser.parse_args()

    delhi, california = load_delhi(args.data_dir), california_hourly(load_pems08(args.data_dir))
    source_scale = road_scale(california.counts)
    source = make_samples(california, np.arange(LAGS - 1, california.hours - HORIZON), source_scale)
    with Parallel(n_jobs=args.jobs) as parallel:
        # One network per test day, each with its own seed, so luck in training averages out.
        pretrained = parallel(
            delayed(fit_network)(*source, source_scale, seed) for seed in range(TEST_DAYS)
        )
        print("pre-trained on California", flush=True)
        test_days = range(delhi.hours // 24 - TEST_DAYS, delhi.hours // 24)
        results = {"test_days": TEST_DAYS, "history": {}}
        for days in HISTORY_DAYS:
            cells = parallel(
                delayed(forecast_day)(delhi, pretrained[seed], day, days, seed)
                for seed, day in enumerate(test_days)
            )
            row = results["history"][str(days)] = summarise(cells)
            line = "  ".join(f"{n} {r['wape']:.1f}" for n, r in row.items())
            print(f"{days:2d} days: {line}", flush=True)

    # For the README figure: all roads together, one hour ahead, longest history.
    results["example_total"] = {
        "actual": np.concatenate([c["actual"][:, 0].sum(1) for c in cells]).tolist(),
        "forecast": np.concatenate(
            [c["california_then_delhi"][:, 0].sum(1) for c in cells]
        ).tolist(),
        "hours_per_day": 24 - HORIZON + 1,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

"""Do festivals and rain matter for Delhi traffic? Writes results/delhi_events.json.

First it describes the effect on traffic. Then it adds the information to gradient boosting
and repeats the rolling 10-day test. Rain needs data/delhi/rain.json, which
scripts/download_data.py fetches; without it only the festival part runs.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from delhi_experiments import TEST_DAYS, summarise
from joblib import Parallel, delayed

from trafficflow.delhi import (
    DELHI_START,
    HOLIDAYS,
    HORIZON,
    LAGS,
    boosting_forecast,
    load_delhi,
    make_samples,
    road_scale,
)
from trafficflow.events import parse_rain, rain_inputs, relative_traffic, with_holidays

HISTORY_DAYS = (5, 10)


def describe(delhi, rain):
    ratio = relative_traffic(delhi)
    by_day = ratio.reshape(-1, 24)
    out = {
        "holidays": {
            name: float(np.mean(by_day[(day - DELHI_START).days])) for day, name in HOLIDAYS.items()
        }
    }
    if rain is not None:
        holiday = np.zeros(len(ratio), dtype=bool)
        for day in HOLIDAYS:
            start = (day - DELHI_START).days * 24
            holiday[start : start + 24] = True
        daytime = (np.arange(len(ratio)) % 24 >= 7) & (np.arange(len(ratio)) % 24 < 22) & ~holiday
        levels = {"dry": rain < 0.1, "light": (rain >= 0.1) & (rain < 2.5), "heavy": rain >= 2.5}
        out["rain"] = {
            name: {
                "hours": int((hours & daytime).sum()),
                "days": len(np.unique(np.flatnonzero(hours & daytime) // 24)),
                "median_relative_traffic": float(np.median(ratio[hours & daytime]))
                if (hours & daytime).any()
                else None,
            }
            for name, hours in levels.items()
        }
        out["rain_mm_by_day"] = rain.reshape(-1, 24).sum(1).tolist()
        out["relative_traffic_by_day"] = by_day.mean(1).tolist()
    return out


def forecast_day(delhi, rain, day, days, seed):
    test_start, first = day * 24, (day - days) * 24
    test = np.arange(test_start - 1, test_start + 24 - HORIZON)
    origins = np.arange(first + LAGS - 1, test_start - HORIZON)
    scale = road_scale(delhi.counts[first:test_start])
    out = {"actual": delhi.counts[test[:, None] + np.arange(1, HORIZON + 1)]}
    for name, data, use_rain in [
        ("plain", delhi, False),
        ("festivals", with_holidays(delhi), False),
        ("rain", delhi, True),
        ("festivals_and_rain", with_holidays(delhi), True),
    ]:
        if use_rain and rain is None:
            continue
        (x, y), (x_test, _) = (make_samples(data, o, scale) for o in (origins, test))
        if use_rain:
            x = np.concatenate([x, rain_inputs(rain, origins, len(scale))], axis=1)
            x_test = np.concatenate([x_test, rain_inputs(rain, test, len(scale))], axis=1)
        out[name] = boosting_forecast(x, y, scale, x_test, seed)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/delhi_events.json"))
    parser.add_argument("--jobs", type=int, default=2, help="parallel processes")
    args = parser.parse_args()

    delhi, rain_path = load_delhi(args.data_dir), args.data_dir / "delhi" / "rain.json"
    rain = parse_rain(rain_path) if rain_path.exists() else None
    if rain is None:
        print("No rain data found, so only festivals are tested. To add it, run:")
        print("  python scripts/download_data.py --only rain")

    results = {"test_days": TEST_DAYS, "effect": describe(delhi, rain), "history": {}}
    for name, value in results["effect"]["holidays"].items():
        print(f"{name}: traffic at {value:.0%} of usual")
    for name, r in results["effect"].get("rain", {}).items():
        if r["hours"]:
            print(
                f"{name}: {r['hours']} daytime hours on {r['days']} days, "
                f"traffic at {r['median_relative_traffic']:.0%} of usual"
            )

    test_days = range(delhi.hours // 24 - TEST_DAYS, delhi.hours // 24)
    with Parallel(n_jobs=args.jobs) as parallel:
        for days in HISTORY_DAYS:
            cells = parallel(
                delayed(forecast_day)(delhi, rain, day, days, seed)
                for seed, day in enumerate(test_days)
            )
            row = results["history"][str(days)] = summarise(cells)
            line = "  ".join(f"{n} {r['wape']:.2f}%" for n, r in row.items())
            print(f"{days:2d} days of history: {line}", flush=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

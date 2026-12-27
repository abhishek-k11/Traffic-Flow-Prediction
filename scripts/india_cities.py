"""Do spread-out measurements also win in five Indian cities? Writes results/india_cities.json.

Uber travel times in Mumbai, Delhi, Bengaluru, Hyderabad and Kolkata, weekdays of 2019.
A city measures every trip that touches 10 survey areas. The 10 areas form 1, 2, 5 or 10
compact groups. In each of 12 draws, 30% of areas are hidden, and the models are scored on
trips between two hidden areas. Every layout in a draw gets the same number of trips.

estimate  fill in the travel times of the hidden trips (July to September)
forecast  from a hidden trip's own last 6 hours, predict the next 3. Trained on April to
          June, tested on July to September, the same kind of task as in delhi_spread.py
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from trafficflow.bengaluru import both_directions, usable_pairs
from trafficflow.cities import CITIES, load_city, survey_areas
from trafficflow.sparse_models import GradientBoosting, NearestTrips
from trafficflow.stats import holm, paired_comparison

SURVEYED = 10
PLACES = (1, 2, 5, 10)
FEWER = (2, 5)  # survey areas, each in its own place
DRAWS = 12
HIDDEN = 0.3
LAGS, AHEAD = 6, 3


def congestion(areas, minutes):
    """Travel time by hour against 2 to 4 am, for trips that have a reading at every hour."""
    complete = np.isfinite(minutes).all(-1) & ~np.eye(len(minutes), dtype=bool)
    ratio = minutes / minutes[..., 2:5].mean(-1, keepdims=True)
    km = np.linalg.norm(areas.xy[:, None] - areas.xy[None], axis=-1)
    middle = complete & (km >= 5) & (km < 15)
    by_hour = np.median(ratio[complete], axis=0)
    return {
        "areas": len(minutes),
        "readings": int(np.isfinite(minutes).sum()),
        "complete_trips": int(complete.sum()),
        "ratio_by_hour": by_hour.tolist(),
        "worst_hour": int(by_hour.argmax()),
        "minutes_per_km_by_hour": np.median(minutes[middle] / km[middle, None], axis=0).tolist(),
        "trips_5_to_15_km": int(middle.sum()),
    }


def history_samples(areas, minutes, pairs):
    """Inputs: the last hours of a trip divided by their mean, that mean, distance and time."""
    pairs = both_directions(pairs)
    series = minutes[pairs[:, 0], pairs[:, 1]]
    km = np.linalg.norm(areas.xy[pairs[:, 0]] - areas.xy[pairs[:, 1]], axis=1)
    x, y, level = [], [], []
    for now in range(LAGS - 1, 24 - AHEAD):
        past = series[:, now - LAGS + 1 : now + 1]
        mean = past.mean(1)
        for ahead in range(1, AHEAD + 1):
            fixed = np.full((len(past), 2), (now, ahead))
            x.append(np.column_stack([past / mean[:, None], mean, km, fixed]))
            y.append(series[:, now + ahead])
            level.append(mean)
    x, y, level = np.concatenate(x), np.concatenate(y), np.concatenate(level)
    ok = np.isfinite(x).all(1) & np.isfinite(y)
    return x[ok], y[ok], level[ok]


def run_draw(areas, estimate, before, after, seed):
    rng = np.random.default_rng([500, seed])
    hidden = np.zeros(len(estimate), dtype=bool)
    hidden[rng.permutation(len(hidden))[: round(HIDDEN * len(hidden))]] = True
    pairs = usable_pairs(estimate)
    test = both_directions(pairs[hidden[pairs].all(1)])
    pool_pairs = pairs[~hidden[pairs].any(1)]
    pool = np.unique(pool_pairs)
    true = estimate[test[:, 0], test[:, 1]]
    ok = np.isfinite(true)
    x_test, y_test, level_test = history_samples(areas, after, test[: len(test) // 2])

    layouts = {f"{SURVEYED}_in_{p}": (SURVEYED, p) for p in PLACES}
    layouts |= {f"{n}_in_{n}": (n, n) for n in FEWER}
    trips = {}
    for name, (count, places) in layouts.items():
        chosen = survey_areas(areas.xy, pool, count, places, rng)
        trips[name] = rng.permutation(pool_pairs[np.isin(pool_pairs, chosen).any(1)])
    budget = min(len(trips[f"{SURVEYED}_in_{p}"]) for p in PLACES)

    out = {}
    for name, train in trips.items():
        train = train[:budget]
        row = {"trips": len(train)}
        for model in (NearestTrips, GradientBoosting):
            guess = model(areas, seed=seed).fit(both_directions(train), estimate).predict(test)
            error = np.abs(guess - true)[ok]
            row[model.__name__] = float(error.sum() / true[ok].sum() * 100)
            row[model.__name__ + "_minutes"] = float(error.mean())
        x, y, level = history_samples(areas, before, train)
        booster = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.08, random_state=seed
        ).fit(x, y / level, sample_weight=level)
        guess = booster.predict(x_test) * level_test
        row["forecast"] = float(np.abs(guess - y_test).sum() / y_test.sum() * 100)
        out[name] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, default=Path("results/india_cities.json"))
    args = parser.parse_args()
    results = {"surveyed_areas": SURVEYED, "draws": DRAWS, "cities": {}}
    metrics = ("NearestTrips", "GradientBoosting", "forecast")
    tests = []
    for city in CITIES:
        start = time.time()
        areas, summer = load_city(city, "2019-3", data_dir=args.data_dir)
        _, spring = load_city(city, "2019-2", data_dir=args.data_dir)
        cache = Path(args.data_dir) / "india" / "draws"
        cache.mkdir(exist_ok=True)
        draws = []
        for seed in range(DRAWS):
            path = cache / f"{city}-{seed}.json"
            if not path.exists():
                path.write_text(json.dumps(run_draw(areas, summer, spring, summer, seed)))
            draws.append(json.loads(path.read_text()))
        layouts = {
            name: {key: float(np.mean([d[name][key] for d in draws])) for key in draws[0][name]}
            for name in draws[0]
        }
        results["cities"][city] = {"congestion": congestion(areas, summer), "layouts": layouts}
        one = f"{SURVEYED}_in_1"
        for metric in metrics:
            for name in (f"{SURVEYED}_in_{SURVEYED}", "5_in_5"):
                a, b = (np.array([d[k][metric] for d in draws]) for k in (name, one))
                tests.append(
                    {"city": city, "metric": metric, "first": name, "second": one}
                    | paired_comparison(a, b)
                )
        print(f"{city} ({time.time() - start:.0f}s)", flush=True)
        for name, row in layouts.items():
            print(f"  {name:9s}", {k: round(v, 2) for k, v in row.items()}, flush=True)
    for row, adjusted in zip(tests, holm([t["p_value"] for t in tests])):
        row["p_adjusted"] = adjusted
        row["draws_won"], row["draws"] = row.pop("days_won"), row.pop("days")
    results["comparisons"] = tests
    args.out.write_text(json.dumps(results, indent=1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

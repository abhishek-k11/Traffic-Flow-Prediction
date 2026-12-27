"""Test a ready-made forecasting model on Delhi. Writes results/delhi_chronos.json.

Chronos-3 (Amazon, December 2026) is pre-trained on many time series and used here without
any extra training. It gets the same history and is scored on the same hours as every
other method. Needs: pip install -e ".[foundation]" and internet for the first download.

Progress is saved after every test day, so the script can be stopped and restarted.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from delhi_experiments import HISTORY_DAYS, TEST_DAYS, summarise

from trafficflow.delhi import HORIZON, load_delhi


def forecast_day(pipeline, counts, day, days, batch_size):
    test_start, first = day * 24, (day - days) * 24
    forecasts = []
    # One call per forecast time. Chronos-3 shares information between the series in a call,
    # so mixing times would let a forecast see later hours of other roads.
    for origin in range(test_start - 1, test_start + 24 - HORIZON):
        history = torch.from_numpy(counts[first : origin + 1].T.copy())[:, None]
        _, median = pipeline.predict_quantiles(
            history, prediction_length=HORIZON, quantile_levels=[0.5], batch_size=batch_size
        )
        forecasts.append(torch.stack(median)[:, 0].T.numpy())
    return np.maximum(np.stack(forecasts), 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="amazon/chronos-3-tiny")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, default=Path("results/delhi_chronos.json"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    from chronos import BaseChronosPipeline

    delhi = load_delhi(args.data_dir)
    pipeline = BaseChronosPipeline.from_pretrained(args.model, device_map=args.device)
    cache = Path(args.data_dir) / "delhi" / "chronos" / args.model.replace("/", "_")
    cache.mkdir(parents=True, exist_ok=True)

    results = {"model": args.model, "test_days": TEST_DAYS, "history": {}}
    test_days = range(delhi.hours // 24 - TEST_DAYS, delhi.hours // 24)
    done, total = 0, len(HISTORY_DAYS) * TEST_DAYS
    for days in HISTORY_DAYS:
        cells = []
        for day in test_days:
            start, path = time.time(), cache / f"history{days}_day{day}.npy"
            if path.exists():
                forecast = np.load(path)
            else:
                forecast = forecast_day(pipeline, delhi.counts, day, days, args.batch_size)
                np.save(path, forecast)
            test = np.arange(day * 24 - 1, day * 24 + 24 - HORIZON)
            actual = delhi.counts[test[:, None] + np.arange(1, HORIZON + 1)]
            cells.append({"actual": actual, "chronos": forecast})
            done += 1
            print(
                f"[{done}/{total}] {days} days of history, test day {day}: "
                f"{time.time() - start:.0f}s",
                flush=True,
            )
        results["history"][str(days)] = summarise(cells)
        print(
            f"==> {days} days: error {results['history'][str(days)]['chronos']['wape']:.1f}%",
            flush=True,
        )
    args.out.write_text(json.dumps(results, indent=1))

    # One-hour-ahead forecasts with the longest history, for the map in app.py.
    one_hour = np.stack([c["chronos"][:, 0] for c in cells]).round().astype(np.uint16)
    np.savez_compressed(
        args.out.with_name("delhi_demo_forecast.npz"),
        forecast=one_hour,  # (days, hours 0 to 21, roads)
        first_day=test_days[0],
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

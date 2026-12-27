"""Test a ready-made forecasting model on Delhi. Writes results/delhi_chronos.json.

Chronos-3 (Amazon, December 2026) is pre-trained on many time series and used here without
any extra training. It gets the same history and is scored on the same hours as every
other method. Needs: pip install -e ".[foundation]" and internet for the first download.

With --area wide it runs on 1,000 roads drawn at random from all 24,938, and writes
results/delhi_wide_chronos.json. Every road would take about two days on a laptop CPU.

Progress is saved after every test day, so the script can be stopped and restarted.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from delhi_experiments import HISTORY_DAYS, TEST_DAYS, summarise
from delhi_wide import sample_roads

from trafficflow.delhi import HORIZON, load_delhi, load_wide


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
    parser.add_argument("--area", choices=["central", "wide"], default="central")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, help="default: a file in results/ for the area")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    from chronos import BaseChronosPipeline

    folder, name = Path(args.data_dir) / "delhi", args.model.replace("/", "_")
    if args.area == "wide":
        delhi = load_wide().data
        delhi.counts = delhi.counts[:, sample_roads(delhi.counts.shape[1])]
        out, cache = Path("results/delhi_wide_chronos.json"), folder / "chronos_wide" / name
    else:
        delhi = load_delhi(args.data_dir)
        out, cache = Path("results/delhi_chronos.json"), folder / "chronos" / name
    out = args.out or out
    pipeline = BaseChronosPipeline.from_pretrained(args.model, device_map=args.device)
    cache.mkdir(parents=True, exist_ok=True)

    results = {
        "model": args.model,
        "roads": delhi.counts.shape[1],
        "test_days": TEST_DAYS,
        "history": {},
    }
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
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()

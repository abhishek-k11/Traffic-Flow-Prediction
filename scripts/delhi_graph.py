"""Do road connections improve the Delhi forecasts? Writes results/delhi_graph.json.

Same rolling test as delhi_experiments.py. Every network is trained twice, with messages
between connected roads and with them switched off. Finished work is cached in
data/delhi/cache, so the script can be stopped and restarted.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from delhi_experiments import TEST_DAYS, summarise
from joblib import Memory, Parallel, delayed

from trafficflow.data import load_pems08
from trafficflow.delhi import (
    HORIZON,
    LAGS,
    california_hourly,
    fit_graph_network,
    graph_forecast,
    load_delhi,
    load_links,
    make_samples,
    road_scale,
)

HISTORY_DAYS = (2, 5, 10)


def link_quality(counts, links):
    """Typical difference in hourly count between a road and the only road it leads into."""
    exits = np.bincount(links[:, 0], minlength=counts.shape[1])
    entries = np.bincount(links[:, 1], minlength=counts.shape[1])
    i, j = links[(exits[links[:, 0]] == 1) & (entries[links[:, 1]] == 1)].T
    gap = np.abs(counts[:, i] - counts[:, j]).sum(0)
    total = np.maximum((counts[:, i] + counts[:, j]).sum(0) / 2, 1)
    return {
        "unbranched_links": len(i),
        "median_difference_percent": float(np.median(gap / total)) * 100,
    }


def forecast_day(delhi, links, pretrained, day, days, seed):
    test_start, first = day * 24, (day - days) * 24
    test = np.arange(test_start - 1, test_start + 24 - HORIZON)
    scale = road_scale(delhi.counts[first:test_start])
    x, y = make_samples(delhi, np.arange(first + LAGS - 1, test_start - HORIZON), scale)
    x_test, _ = make_samples(delhi, test, scale)
    out = {"actual": delhi.counts[test[:, None] + np.arange(1, HORIZON + 1)]}
    for use_graph, base in zip((True, False), pretrained):
        tag = "graph" if use_graph else "no_graph"
        models = {
            "california_only": base,
            "delhi_only": fit_graph_network(x, y, scale, links, seed, use_graph),
            "california_then_delhi": fit_graph_network(
                x, y, scale, links, seed, use_graph, base, lr=5e-4
            ),
        }
        for name, model in models.items():
            out[f"{name}_{tag}"] = graph_forecast(model, x_test, scale, links)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, default=Path("results/delhi_graph.json"))
    parser.add_argument("--jobs", type=int, default=2, help="parallel processes")
    args = parser.parse_args()

    delhi, links = load_delhi(args.data_dir), load_links(args.data_dir)
    pems = load_pems08(args.data_dir)
    california, source_links = california_hourly(pems), np.argwhere(pems.adjacency > 0)
    source_scale = road_scale(california.counts)
    source = make_samples(california, np.arange(LAGS - 1, california.hours - HORIZON), source_scale)
    results = {"test_days": TEST_DAYS, "links": link_quality(delhi.counts, links), "history": {}}
    print(results["links"], flush=True)

    memory = Memory(Path(args.data_dir) / "delhi" / "cache", verbose=0)
    train, forecast = memory.cache(fit_graph_network), memory.cache(forecast_day)
    with Parallel(n_jobs=args.jobs) as parallel:
        trained = parallel(
            delayed(train)(*source, source_scale, source_links, seed, use_graph, batch=16)
            for seed in range(TEST_DAYS)
            for use_graph in (True, False)
        )
        pretrained = list(zip(trained[::2], trained[1::2]))
        print("pre-trained on California", flush=True)
        test_days = range(delhi.hours // 24 - TEST_DAYS, delhi.hours // 24)
        for days in HISTORY_DAYS:
            cells = parallel(
                delayed(forecast)(delhi, links, pretrained[seed], day, days, seed)
                for seed, day in enumerate(test_days)
            )
            row = results["history"][str(days)] = summarise(cells)
            line = "  ".join(f"{n} {r['wape']:.1f}" for n, r in row.items())
            print(f"{days:2d} days: {line}", flush=True)
            args.out.write_text(json.dumps(results, indent=1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()

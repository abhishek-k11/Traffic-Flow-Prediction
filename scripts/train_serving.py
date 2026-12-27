"""Train the two models behind the API and save them in checkpoints/."""

import argparse
from pathlib import Path

import numpy as np

from trafficflow.bengaluru import load_quarter, load_wards, split_by_pair, usable_pairs
from trafficflow.data import load_pems08
from trafficflow.delhi import (
    HORIZON,
    LAGS,
    california_hourly,
    fit_network,
    load_delhi,
    make_samples,
    road_scale,
)
from trafficflow.serving import save_flow_model, save_travel_time_model
from trafficflow.sparse_models import ConformalRange, WardGraphNetwork


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()

    # Bengaluru: 80% of ward pairs, the same setup as the "80% observed" row in the README.
    wards = load_wards(args.data_dir / "bengaluru" / "wards.json")
    minutes = load_quarter("2018-4", args.data_dir)
    pairs, _ = split_by_pair(usable_pairs(minutes), 0.8, np.random.default_rng(0))
    travel = ConformalRange(WardGraphNetwork(wards)).fit(pairs, minutes)
    save_travel_time_model(travel, args.out_dir / "api_bengaluru.pt")

    # Delhi: California first, then all 20 days of Delhi.
    model = None
    for data, lr in [
        (california_hourly(load_pems08(args.data_dir)), 2e-3),
        (load_delhi(args.data_dir), 5e-4),
    ]:
        scale = road_scale(data.counts)
        x, y = make_samples(data, np.arange(LAGS - 1, data.hours - HORIZON), scale)
        model = fit_network(x, y, scale, seed=0, pretrained=model, lr=lr)
    save_flow_model(model, args.out_dir / "api_delhi.pt")
    print(f"saved models in {args.out_dir}")


if __name__ == "__main__":
    main()

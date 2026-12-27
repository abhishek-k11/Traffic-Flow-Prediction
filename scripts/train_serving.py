"""Train the models behind the API and the Kafka stream, and save them in checkpoints/."""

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
    load_wide,
    make_samples,
    road_scale,
)
from trafficflow.serving import save_flow_model, save_travel_time_model
from trafficflow.sparse_models import ConformalRange, WardGraphNetwork
from trafficflow.streaming import save_stream_model


def train_flow(data, hours, pretrained, lr):
    """Fit on the first ``hours`` only, and return the network with each road's average."""
    scale = road_scale(data.counts[:hours])
    x, y = make_samples(data, np.arange(LAGS - 1, hours - HORIZON), scale)
    return fit_network(x, y, scale, seed=0, pretrained=pretrained, lr=lr), scale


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

    # Delhi: California first, then Delhi. The API model may use all 20 days and all roads of
    # the wide area, because models trained in one area do worse elsewhere. The stream replays
    # the last 10 days in central Delhi, so its model must only see the first 10.
    california, delhi = california_hourly(load_pems08(args.data_dir)), load_delhi(args.data_dir)
    base = train_flow(california, california.hours, None, 2e-3)[0]
    wide = load_wide().data
    save_flow_model(train_flow(wide, wide.hours, base, 5e-4)[0], args.out_dir / "api_delhi.pt")
    with np.load(args.data_dir / "delhi" / "counts.npz") as archive:
        segments = archive["segments"].tolist()
    model, scale = train_flow(delhi, 10 * 24, base, 5e-4)
    save_stream_model(model, scale, segments, args.out_dir / "stream_delhi.pt")
    print(f"saved models in {args.out_dir}")


if __name__ == "__main__":
    main()

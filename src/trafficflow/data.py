"""Loading, splitting and windowing the PEMS08 dataset."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

STEPS_PER_DAY = 288  # one reading every 5 minutes
START = datetime(2016, 7, 1)  # first reading in PEMS08 (a Friday)
HISTORY = 12  # model sees the last hour...
HORIZON = 12  # ...and predicts the next hour


@dataclass
class TrafficData:
    """Vehicle counts for every sensor, plus calendar features and the road graph."""

    flow: np.ndarray  # (time, sensors), vehicles per 5 minutes
    time_of_day: np.ndarray  # (time,), 0..287
    day_of_week: np.ndarray  # (time,), Monday = 0
    adjacency: np.ndarray  # (sensors, sensors), directed, weights in [0, 1]

    @property
    def num_sensors(self) -> int:
        return self.flow.shape[1]


def calendar_features(num_steps: int) -> tuple[np.ndarray, np.ndarray]:
    steps = np.arange(num_steps)
    return steps % STEPS_PER_DAY, (steps // STEPS_PER_DAY + START.weekday()) % 7


def timestamp(step: int) -> datetime:
    return START + timedelta(minutes=5 * int(step))


def build_adjacency(csv_path: Path, num_sensors: int) -> np.ndarray:
    """Turn road distances into edge weights with a Gaussian kernel.

    Close sensors get a weight near 1, distant ones a weight near 0.
    """
    with open(csv_path, newline="") as f:
        edges = [(int(r["from"]), int(r["to"]), float(r["cost"])) for r in csv.DictReader(f)]
    sigma = np.std([cost for *_, cost in edges]) or 1.0
    adjacency = np.zeros((num_sensors, num_sensors), dtype=np.float32)
    for src, dst, cost in edges:
        adjacency[src, dst] = np.exp(-((cost / sigma) ** 2))
    return adjacency


def load_pems08(data_dir: str | Path = "data") -> TrafficData:
    data_dir = Path(data_dir)
    npz_path = data_dir / "PEMS08.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"{npz_path} not found. Run: python scripts/download_data.py")
    with np.load(npz_path) as archive:
        flow = archive["data"][..., 0].astype(np.float32)  # channels: flow, occupancy, speed
    tod, dow = calendar_features(len(flow))
    return TrafficData(flow, tod, dow, build_adjacency(data_dir / "PEMS08.csv", flow.shape[1]))


def split_origins(
    num_steps: int, history: int = HISTORY, horizon: int = HORIZON
) -> dict[str, np.ndarray]:
    """Chronological 60/20/20 split.

    An origin ``t`` means: read steps ``t-history+1 .. t``, predict ``t+1 .. t+horizon``.
    Every target stays inside its own split, so no test or validation label is ever
    seen in training. Inputs at the start of a split may reach back into the previous
    one, which is what would happen in real use.
    """
    train_end, val_end = int(num_steps * 0.6), int(num_steps * 0.8)
    return {
        "train": np.arange(history - 1, train_end - horizon),
        "val": np.arange(train_end - 1, val_end - horizon),
        "test": np.arange(val_end - 1, num_steps - horizon),
    }


class WindowLoader:
    """Yields batches of (history, time_of_day, day_of_week, target) tensors.

    Windows are cut by indexing one shared tensor, which is much faster on CPU than a
    per-sample ``Dataset``.
    """

    def __init__(
        self,
        data: TrafficData,
        origins: np.ndarray,
        batch_size: int = 64,
        shuffle: bool = False,
        history: int = HISTORY,
        horizon: int = HORIZON,
    ):
        self.flow = torch.from_numpy(data.flow)
        self.tod = torch.from_numpy(data.time_of_day)
        self.dow = torch.from_numpy(data.day_of_week)
        self.origins = torch.from_numpy(np.asarray(origins))
        self.batch_size, self.shuffle = batch_size, shuffle
        self.past = torch.arange(-history + 1, 1)
        self.future = torch.arange(1, horizon + 1)

    def __len__(self) -> int:
        return -(-len(self.origins) // self.batch_size)

    def __iter__(self):
        origins = self.origins
        if self.shuffle:
            origins = origins[torch.randperm(len(origins))]
        for t in origins.split(self.batch_size):
            yield (
                self.flow[t[:, None] + self.past],
                self.tod[t],
                self.dow[t],
                self.flow[t[:, None] + self.future],
            )

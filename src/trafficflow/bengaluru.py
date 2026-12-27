"""Bengaluru ward-to-ward travel times (Uber Movement, 2016-2018).

Each quarter becomes a ``(198, 198, 24)`` array: mean travel time in minutes from ward
``o`` to ward ``d`` at hour ``h``. Pairs that Uber withheld for privacy are NaN.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import MiniBatchKMeans

QUARTERS = [f"{year}-{q}" for year in (2016, 2017, 2018) for q in (1, 2, 3, 4)]
NUM_WARDS = 198
KM_PER_DEGREE = 111.32


@dataclass
class Wards:
    names: list[str]
    xy: np.ndarray  # (wards, 2) centroid in km, relative to the mean centroid
    adjacency: np.ndarray  # (wards, wards), 1 where two wards share a border
    polygons: list[list[np.ndarray]]  # outer rings in the same km coordinates


def _ring_centroid(ring: np.ndarray) -> tuple[float, np.ndarray]:
    origin = ring[0]
    p, q = ring[:-1] - origin, ring[1:] - origin
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    area = cross.sum() / 2
    return abs(area), origin + ((p + q) * cross[:, None]).sum(0) / (6 * area)


def load_wards(path: str | Path) -> Wards:
    features = json.loads(Path(path).read_text(encoding="utf-8"))["features"]
    features.sort(key=lambda f: int(f["properties"]["MOVEMENT_ID"]))
    names, polygons, centroids = [], [], []
    corner_owners = defaultdict(set)
    for ward, feature in enumerate(features):
        names.append(feature["properties"]["WARD_NAME"])
        shapes = feature["geometry"]["coordinates"]
        rings = [np.array(polygon[0], dtype=float) for polygon in shapes]
        for polygon in shapes:
            for ring in polygon:
                for lon, lat in ring:
                    corner_owners[round(lon, 5), round(lat, 5)].add(ward)
        polygons.append(rings)
        centroids.append(max((_ring_centroid(r) for r in rings), key=lambda c: c[0])[1])

    centroids = np.array(centroids)
    centre = centroids.mean(0)
    scale = np.array([KM_PER_DEGREE * np.cos(np.radians(centre[1])), KM_PER_DEGREE])
    adjacency = np.zeros((len(names), len(names)), dtype=np.float32)
    for owners in corner_owners.values():
        for a in owners:
            for b in owners:
                if a != b:
                    adjacency[a, b] = 1
    polygons = [[(ring - centre) * scale for ring in rings] for rings in polygons]
    return Wards(names, (centroids - centre) * scale, adjacency, polygons)


def parse_quarter(csv_path: str | Path) -> np.ndarray:
    """Read one HourlyAggregate CSV (about 800k rows) into a dense array of minutes."""
    minutes = np.full((NUM_WARDS, NUM_WARDS, 24), np.nan, dtype=np.float32)
    with open(csv_path, newline="") as f:
        rows = csv.reader(f)
        if next(rows)[:4] != ["sourceid", "dstid", "hod", "mean_travel_time"]:
            raise ValueError(f"unexpected columns in {csv_path}")
        for src, dst, hour, seconds, *_ in rows:
            minutes[int(src) - 1, int(dst) - 1, int(hour)] = float(seconds) / 60
    return minutes


def load_quarter(quarter: str, data_dir: str | Path = "data") -> np.ndarray:
    path = Path(data_dir) / "bengaluru" / f"{quarter}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    with np.load(path) as archive:
        return archive["minutes"]


def usable_pairs(minutes: np.ndarray) -> np.ndarray:
    """Unordered pairs (a < b) with at least one reading in either direction.

    A->B and B->A cover almost the same roads. They are always kept on the same side of
    a split; otherwise the reverse trip would leak the answer.
    """
    seen = np.isfinite(minutes).any(-1)
    return np.argwhere(np.triu(seen | seen.T, k=1))


def both_directions(pairs: np.ndarray) -> np.ndarray:
    return np.concatenate([pairs, pairs[:, ::-1]])


def split_by_pair(pairs: np.ndarray, observed: float, rng: np.random.Generator):
    """Hide 20% of pairs for testing, then reveal ``observed`` (share of all pairs).

    For one seed the test pairs are identical at every ``observed`` level, and smaller
    training sets are subsets of larger ones.
    """
    order = rng.permutation(len(pairs))
    num_test = len(pairs) // 5
    num_train = min(round(observed * len(pairs)), len(pairs) - num_test)
    return pairs[order[num_test : num_test + num_train]], pairs[order[:num_test]]


def split_by_ward(pairs: np.ndarray, hidden_share: float, rng: np.random.Generator):
    """Hide whole wards: the test set is every pair that touches a hidden ward."""
    hidden = np.zeros(NUM_WARDS, dtype=bool)
    hidden[rng.permutation(NUM_WARDS)[: round(hidden_share * NUM_WARDS)]] = True
    touches = hidden[pairs].any(1)
    return pairs[~touches], pairs[touches]


def pair_features(xy: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Geometry only: where a trip starts and ends, how long it is, how central it is."""
    start, end = xy[pairs[:, 0]], xy[pairs[:, 1]]
    delta = end - start
    distance = np.linalg.norm(delta, axis=1, keepdims=True)
    middle = np.linalg.norm((start + end) / 2, axis=1, keepdims=True)
    return np.concatenate(
        [start, end, delta / np.maximum(distance, 1e-6), np.log(distance), middle], axis=1
    ).astype(np.float32)


def choose_survey(pool: np.ndarray, budget: int, xy: np.ndarray, strategy: str, seed: int):
    """Pick which ``budget`` pairs from ``pool`` a city should measure.

    random  any pairs
    spread  pairs covering the map evenly (k-means on both endpoints)
    hubs    every pair touching a few randomly chosen wards, like surveying at a few sites
    """
    rng = np.random.default_rng(seed)
    if strategy == "random":
        return pool[rng.permutation(len(pool))[:budget]]
    if strategy == "spread":
        points = np.concatenate([xy[pool[:, 0]], xy[pool[:, 1]]], axis=1)
        means = MiniBatchKMeans(budget, random_state=seed, n_init=1, batch_size=2048).fit(points)
        nearest = np.unique(cKDTree(points).query(means.cluster_centers_)[1])
        rest = np.setdiff1d(np.arange(len(pool)), nearest)
        extra = rng.permutation(rest)[: budget - len(nearest)]
        return pool[np.concatenate([nearest, extra])]
    if strategy == "hubs":
        rank = rng.permutation(NUM_WARDS)
        return pool[np.argsort(rank[pool].min(1), kind="stable")[:budget]]
    raise ValueError(f"unknown strategy {strategy!r}")

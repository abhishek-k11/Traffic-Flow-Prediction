"""Travel times between areas of five large Indian cities (Uber Movement, 2019).

Mumbai, Delhi, Bengaluru, Hyderabad and Kolkata. Areas are wards, or hexagonal cells in
Mumbai. The files come from the archive that Akbar, Couture, Duranton and Storeygard kept
for "Mobility and Congestion in Urban India" (https://doi.org/10.5281/zenodo.10479336).
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .bengaluru import KM_PER_DEGREE, Wards, _ring_centroid

CITIES = {
    "Mumbai": "mumbai-hexclusters",
    "Delhi": "new_delhi-wards",
    "Bengaluru": "bangalore-wards",
    "Hyderabad": "hyderabad-wards",
    "Kolkata": "kolkata-wards",
}


def parse_areas(collection: dict) -> tuple[Wards, np.ndarray]:
    """Areas ordered by MOVEMENT_ID, and the longitude and latitude used as their origin."""
    features = sorted(collection["features"], key=lambda f: int(f["properties"]["MOVEMENT_ID"]))
    names, polygons, centroids, owners = [], [], [], defaultdict(set)
    for area, feature in enumerate(features):
        shapes = feature["geometry"]["coordinates"]
        if feature["geometry"]["type"] == "Polygon":
            shapes = [shapes]
        rings = [np.array(shape[0], dtype=float)[:, :2] for shape in shapes]
        names.append(feature["properties"]["DISPLAY_NAME"])
        polygons.append(rings)
        centroids.append(max((_ring_centroid(r) for r in rings), key=lambda c: c[0])[1])
        for lon, lat in np.concatenate(rings).round(5):
            owners[lon, lat].add(area)
    centroids = np.array(centroids)
    centre = centroids.mean(0)
    scale = np.array([KM_PER_DEGREE * np.cos(np.radians(centre[1])), KM_PER_DEGREE])
    adjacency = np.zeros((len(names), len(names)), dtype=np.float32)
    for group in owners.values():
        for a in group:
            for b in group - {a}:
                adjacency[a, b] = 1
    polygons = [[(ring - centre) * scale for ring in rings] for rings in polygons]
    return Wards(names, (centroids - centre) * scale, adjacency, polygons), centre


def load_city(city: str, quarter: str = "2019-3", days: str = "OnlyWeekdays", data_dir="data"):
    """``(areas, minutes)``: minutes[o, d, h] is the mean travel time, NaN where withheld."""
    folder, name = Path(data_dir) / "india", CITIES[city]
    path = folder / "uber.zip"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    with zipfile.ZipFile(path) as archive:
        shape = f"uber/shapefile/{name.replace('-', '_')}.json"
        areas, _ = parse_areas(json.loads(archive.read(shape)))
        cache = folder / f"{name}-{quarter}-{days}.npz"
        if not cache.exists():
            minutes = np.full((len(areas.names), len(areas.names), 24), np.nan, dtype=np.float32)
            member = f"uber/movement/{name}-{quarter}-{days}-HourlyAggregate.csv"
            with archive.open(member) as f:
                rows = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
                next(rows)
                for start, end, hour, seconds, *_ in rows:
                    minutes[int(start) - 1, int(end) - 1, int(hour)] = float(seconds) / 60
            np.savez_compressed(cache, minutes=minutes)
    with np.load(cache) as saved:
        return areas, saved["minutes"]


def survey_areas(xy: np.ndarray, pool: np.ndarray, count: int, places: int, rng) -> np.ndarray:
    """``count`` areas from ``pool`` in ``places`` compact groups around random centres."""
    if count % places:
        raise ValueError("count must be a multiple of places")
    chosen: list[int] = []
    for centre in rng.choice(pool, places, replace=False):
        free = np.setdiff1d(pool, chosen)
        distance = np.hypot(*(xy[free] - xy[centre]).T)
        chosen.extend(free[np.argsort(distance, kind="stable")[: count // places]].tolist())
    return np.array(chosen)

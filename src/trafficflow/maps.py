"""Shapes and colours for the maps in app.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RAMP = np.array([[220, 235, 251], [37, 125, 224], [11, 47, 92]], dtype=float)  # light to dark
NO_DATA = [225, 225, 225]


def ramp_colors(values: np.ndarray, low: float, high: float) -> list[list[int]]:
    """Light blue for low values, dark blue for high. Missing values are grey."""
    values = np.asarray(values, dtype=float)
    missing = ~np.isfinite(values)
    share = np.clip((np.where(missing, low, values) - low) / max(high - low, 1e-9), 0, 1)
    colors = np.stack([np.interp(share, [0, 0.5, 1], RAMP[:, c]) for c in range(3)], axis=1)
    colors[missing] = NO_DATA
    return colors.round().astype(int).tolist()


def keep_left(lines: np.ndarray, metres: float = 7.0) -> np.ndarray:
    """Shift each road to the left of its direction of travel, as traffic drives in India.

    Without this, the two directions of a road would be drawn on top of each other.
    """
    lon_metres = 111_320 * np.cos(np.radians(lines[:, 1].mean()))
    east = (lines[:, 2] - lines[:, 0]) * lon_metres
    north = (lines[:, 3] - lines[:, 1]) * 110_900
    length = np.maximum(np.hypot(east, north), 1e-9)
    shift = np.stack([-north / length * metres / lon_metres, east / length * metres / 110_900], 1)
    return lines + np.concatenate([shift, shift], axis=1)


def ward_polygons(path: str | Path) -> list[dict]:
    """One entry per polygon: ward index (ordered like ``load_wards``) and its outline."""
    features = json.loads(Path(path).read_text(encoding="utf-8"))["features"]
    features.sort(key=lambda f: int(f["properties"]["MOVEMENT_ID"]))
    return [
        {"ward": ward, "outline": [[round(x, 4), round(y, 4)] for x, y in polygon[0]]}
        for ward, feature in enumerate(features)
        for polygon in feature["geometry"]["coordinates"]
    ]

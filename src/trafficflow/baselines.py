"""Simple forecasters. A neural network is only interesting if it beats these."""

from __future__ import annotations

import numpy as np

from .data import HISTORY, HORIZON, STEPS_PER_DAY, TrafficData


def targets(data: TrafficData, origins: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    return data.flow[origins[:, None] + np.arange(1, horizon + 1)]


def last_value(data: TrafficData, origins: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """Assume traffic stays exactly as it is now."""
    return np.repeat(data.flow[origins][:, None], horizon, axis=1)


def historical_average(
    data: TrafficData, train_end: int, origins: np.ndarray, horizon: int = HORIZON
) -> np.ndarray:
    """Mean training flow for the same sensor, weekday and time of day."""
    slot = data.day_of_week * STEPS_PER_DAY + data.time_of_day
    totals = np.zeros((7 * STEPS_PER_DAY, data.num_sensors))
    np.add.at(totals, slot[:train_end], data.flow[:train_end])
    counts = np.bincount(slot[:train_end], minlength=len(totals))[:, None]
    profile = totals / np.maximum(counts, 1)
    return profile[slot[origins[:, None] + np.arange(1, horizon + 1)]].astype(np.float32)


def linear_regression(
    data: TrafficData,
    train_origins: np.ndarray,
    origins: np.ndarray,
    history: int = HISTORY,
    horizon: int = HORIZON,
    ridge: float = 1.0,
) -> np.ndarray:
    """One ridge regression per sensor: last hour in, next hour out."""
    past, future = np.arange(-history + 1, 1), np.arange(1, horizon + 1)
    pred = np.empty((len(origins), horizon, data.num_sensors), dtype=np.float32)
    for s in range(data.num_sensors):
        series = data.flow[:, s].astype(np.float64)
        x, y = series[train_origins[:, None] + past], series[train_origins[:, None] + future]
        x_mean, y_mean = x.mean(0), y.mean(0)
        xc = x - x_mean
        weights = np.linalg.solve(xc.T @ xc + ridge * np.eye(history), xc.T @ (y - y_mean))
        pred[:, :, s] = (series[origins[:, None] + past] - x_mean) @ weights + y_mean
    return pred

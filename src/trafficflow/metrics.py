"""Forecast error metrics."""

from __future__ import annotations

import numpy as np


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.abs(pred - true).mean())


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(((pred - true) ** 2).mean()))


def mape(pred: np.ndarray, true: np.ndarray) -> float:
    """Percentage error. Zero counts are skipped because the ratio is undefined there."""
    mask = true > 0
    return float((np.abs(pred[mask] - true[mask]) / true[mask]).mean() * 100)


def evaluate(pred: np.ndarray, true: np.ndarray) -> dict:
    """Score predictions of shape (samples, horizon, sensors)."""
    score = lambda p, t: {"mae": mae(p, t), "rmse": rmse(p, t), "mape": mape(p, t)}  # noqa: E731
    return {
        "average": score(pred, true),
        "by_step": [score(pred[:, h], true[:, h]) for h in range(true.shape[1])],
    }

"""Paired tests for comparing two methods on the same test days."""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def paired_comparison(a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 0) -> dict:
    """Compare errors ``a`` and ``b`` measured on the same days. Negative favours ``a``."""
    difference = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = rng.choice(difference, (resamples, len(difference))).mean(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean_difference": float(difference.mean()),
        "low": float(low),
        "high": float(high),
        "days_won": int((difference < 0).sum()),
        "days": len(difference),
        "p_value": float(wilcoxon(difference).pvalue) if difference.any() else 1.0,
    }


def holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment for multiple comparisons."""
    order, count = np.argsort(p_values), len(p_values)
    adjusted, running = [0.0] * count, 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * p_values[index]))
        adjusted[index] = float(running)
    return adjusted

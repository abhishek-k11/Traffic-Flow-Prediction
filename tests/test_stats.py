import numpy as np
import pytest

from trafficflow.stats import holm, paired_comparison


def test_consistent_difference_is_detected():
    a = np.arange(10.0)
    result = paired_comparison(a, a + np.linspace(1, 2, 10))
    assert result["days_won"] == 10 and result["high"] < 0
    assert result["p_value"] == pytest.approx(2 / 2**10)  # smallest possible with 10 days


def test_identical_methods_are_not_different():
    assert paired_comparison(np.ones(10), np.ones(10))["p_value"] == 1.0


def test_holm_matches_a_worked_example():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])

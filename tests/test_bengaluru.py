import json

import numpy as np
import pytest

from trafficflow.bengaluru import (
    NUM_WARDS,
    Wards,
    both_directions,
    choose_survey,
    load_wards,
    parse_quarter,
    split_by_pair,
    split_by_ward,
    usable_pairs,
)
from trafficflow.sparse_models import SPARSE_MODELS, ConformalRange, GradientBoosting


@pytest.fixture(scope="module")
def city():
    """A made-up city: wards on a grid, travel time from distance plus a slow quarter."""
    rng = np.random.default_rng(0)
    xy = np.stack(np.divmod(np.arange(NUM_WARDS), 14), axis=1).astype(float)
    gap = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    slow = 1 + 0.5 * (xy[:, 0] > 7)
    peak = 1 + 0.6 * np.exp(-((np.arange(24) - 18) ** 2) / 8)
    minutes = (gap * 4 * np.sqrt(slow[:, None] * slow[None]))[..., None] * peak
    minutes = minutes * rng.normal(1, 0.02, minutes.shape)
    minutes[gap == 0] = np.nan
    wards = Wards([str(i) for i in range(NUM_WARDS)], xy, (np.abs(gap - 1) < 1e-6).astype("f4"), [])
    return wards, minutes.astype(np.float32)


def as_set(pairs):
    return {frozenset(p) for p in pairs.tolist()}


def test_pair_split_never_shares_a_pair_in_either_direction(city):
    train, test = split_by_pair(usable_pairs(city[1]), 0.8, np.random.default_rng(1))
    assert not as_set(both_directions(train)) & as_set(both_directions(test))


def test_test_pairs_fixed_and_training_sets_nested(city):
    pairs = usable_pairs(city[1])
    small, test_a = split_by_pair(pairs, 0.05, np.random.default_rng(1))
    large, test_b = split_by_pair(pairs, 0.40, np.random.default_rng(1))
    assert np.array_equal(test_a, test_b)
    assert as_set(small) < as_set(large)


def test_hidden_wards_never_appear_in_training(city):
    train, test = split_by_ward(usable_pairs(city[1]), 0.2, np.random.default_rng(1))
    hidden = set(range(NUM_WARDS)) - set(np.unique(train).tolist())
    assert len(hidden) == round(0.2 * NUM_WARDS)
    assert all(hidden & set(p) for p in test.tolist())


@pytest.mark.parametrize("name", SPARSE_MODELS)
def test_models_learn_and_never_read_test_pairs(name, city):
    wards, minutes = city
    train, test = split_by_pair(usable_pairs(minutes), 0.1, np.random.default_rng(0))
    train, test = both_directions(train), both_directions(test)
    visible = np.full_like(minutes, np.nan)
    visible[train[:, 0], train[:, 1]] = minutes[train[:, 0], train[:, 1]]
    pred = SPARSE_MODELS[name](wards, seed=0).fit(train, visible).predict(test)
    true = minutes[test[:, 0], test[:, 1]]
    assert pred.shape == (len(test), 24) and np.isfinite(pred).all()
    assert (np.abs(pred - true) / true).mean() < (0.25 if name == "distance" else 0.12)


def test_parse_quarter(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text("sourceid,dstid,hod,mean_travel_time,sd\n1,2,7,600,1\n198,1,23,90,1\n")
    minutes = parse_quarter(path)
    assert minutes[0, 1, 7] == 10 and minutes[197, 0, 23] == 1.5
    assert np.isfinite(minutes).sum() == 2


def test_load_wards_centroids_and_borders(tmp_path):
    def square(ward, x):
        ring = [[x, 12], [x + 0.01, 12], [x + 0.01, 12.01], [x, 12.01], [x, 12]]
        return {
            "properties": {"MOVEMENT_ID": str(ward), "WARD_NAME": f"w{ward}"},
            "geometry": {"type": "MultiPolygon", "coordinates": [[ring]]},
        }

    path = tmp_path / "wards.json"
    path.write_text(json.dumps({"features": [square(3, 77.05), square(2, 77.01), square(1, 77.0)]}))
    wards = load_wards(path)
    assert wards.names == ["w1", "w2", "w3"]
    assert wards.adjacency.tolist() == [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    assert np.linalg.norm(wards.xy[1] - wards.xy[0]) == pytest.approx(1.089, abs=0.01)


@pytest.mark.parametrize("strategy", ["random", "spread", "hubs"])
def test_survey_returns_exact_budget_without_repeats(strategy, city):
    pool = usable_pairs(city[1])
    chosen = choose_survey(pool, 150, city[0].xy, strategy, seed=0)
    assert len(chosen) == len(as_set(chosen)) == 150
    assert as_set(chosen) <= as_set(pool)


def test_hub_survey_touches_few_wards_at_one_end(city):
    chosen = choose_survey(usable_pairs(city[1]), 390, city[0].xy, "hubs", seed=0)
    counts = np.bincount(chosen.ravel(), minlength=NUM_WARDS)
    hubs = np.argsort(counts)[-2:]
    assert np.isin(chosen, hubs).any(1).all()


def test_ranges_contain_about_the_promised_share(city):
    wards, minutes = city
    train, test = split_by_pair(usable_pairs(minutes), 0.2, np.random.default_rng(0))
    test = both_directions(test)
    model = ConformalRange(GradientBoosting(wards), level=0.9).fit(train, minutes)
    low, high = model.predict_range(test)
    true = minutes[test[:, 0], test[:, 1]]
    assert 0.87 < ((true >= low) & (true <= high)).mean() < 0.93


def test_ranges_hold_for_short_trips_too(city):
    wards, minutes = city
    rng = np.random.default_rng(3)
    gap = np.linalg.norm(wards.xy[:, None] - wards.xy[None], axis=-1)
    noise = rng.normal(0, 0.3 / np.maximum(gap, 1), gap.shape)  # short trips are erratic
    minutes = minutes * np.exp(noise)[..., None].astype(np.float32)
    train, test = split_by_pair(usable_pairs(minutes), 0.4, np.random.default_rng(0))
    model = ConformalRange(GradientBoosting(wards), level=0.9).fit(train, minutes)
    test = both_directions(test[gap[test[:, 0], test[:, 1]] < 3])
    low, high = model.predict_range(test)
    true = minutes[test[:, 0], test[:, 1]]
    assert (
        (true >= low) & (true <= high)
    ).mean() > 0.7  # one margin for all distances gives about 0.47

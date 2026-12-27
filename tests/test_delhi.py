import numpy as np
import pytest
import torch

from trafficflow.delhi import (
    HORIZON,
    LAGS,
    HourlyCounts,
    RoadGraphNet,
    boosting_forecast,
    fit_graph_network,
    fit_network,
    graph_forecast,
    hourly_profile,
    make_samples,
    neighbour_lists,
    network_forecast,
    parse_delhi,
    parse_links,
    road_scale,
    same_hour_yesterday,
)


@pytest.fixture(scope="module")
def city():
    """Eight made-up days on 30 roads: a daily cycle, half the traffic at weekends."""
    rng = np.random.default_rng(0)
    hours = np.arange(8 * 24)
    weekend = (hours // 24) % 7 >= 5
    cycle = (1.2 - np.cos(2 * np.pi * (hours % 24) / 24)) * np.where(weekend, 0.5, 1.0)
    counts = cycle[:, None] * rng.uniform(5, 200, 30) * rng.normal(1, 0.05, (len(hours), 30))
    return HourlyCounts(counts.astype(np.float32), weekend)


def test_samples_line_up_with_the_series(city):
    origins, scale = np.array([50, 51]), np.ones(30, dtype=np.float32)
    x, y = make_samples(city, origins, scale)
    road = 7
    assert np.array_equal(x[30 + road, :LAGS], city.counts[28:52, road])
    assert np.array_equal(y[30 + road], city.counts[52:55, road])
    # The first lags are the target hours one day earlier, which RoadNet relies on.
    assert np.array_equal(x[road, :HORIZON], same_hour_yesterday(city, origins)[0, :, road])


def test_profile_uses_only_observed_hours(city):
    observed, origins = np.arange(48), np.arange(60, 70)
    before = hourly_profile(city, observed, origins)
    changed = HourlyCounts(city.counts.copy(), city.weekend)
    changed.counts[48:] = 9999
    assert np.array_equal(before, hourly_profile(changed, observed, origins))


def test_profile_falls_back_when_no_weekend_was_observed(city):
    saturday = np.array([5 * 24 + 3])
    assert np.isfinite(hourly_profile(city, np.arange(48), saturday)).all()


def test_network_and_boosting_beat_yesterday(city):
    observed, test = np.arange(4 * 24), np.arange(4 * 24 - 1, 5 * 24 - HORIZON)
    scale = road_scale(city.counts[observed])
    x, y = make_samples(city, np.arange(LAGS - 1, 4 * 24 - HORIZON), scale)
    x_test, y_test = make_samples(city, test, scale)
    true = city.counts[test[:, None] + np.arange(1, HORIZON + 1)]
    error = {
        "yesterday": np.abs(same_hour_yesterday(city, test) - true).mean(),
        "boosting": np.abs(boosting_forecast(x, y, scale, x_test) - true).mean(),
    }
    network = fit_network(x, y, scale, seed=0, max_steps=600)
    error["network"] = np.abs(network_forecast(network, x_test, scale) - true).mean()
    assert error["network"] < error["yesterday"]
    assert error["boosting"] < error["yesterday"]


def test_fine_tuning_leaves_the_pretrained_network_unchanged(city):
    scale = road_scale(city.counts)
    x, y = make_samples(city, np.arange(LAGS - 1, 90), scale)
    base = fit_network(x, y, scale, seed=0, max_steps=100)
    before = network_forecast(base, x, scale)
    fit_network(x, y, scale, seed=1, pretrained=base, max_steps=100)
    assert np.array_equal(before, network_forecast(base, x, scale))


def test_parse_delhi_rejects_gaps(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("date,hour,segment_id,probe_count\n2024-08-11,0,b,4\n2024-08-11,0,a,3\n")
    counts, segments = parse_delhi(path)
    assert segments == ["a", "b"] and counts.tolist() == [[3, 4]]
    path.write_text("date,hour,segment_id,probe_count\n2024-08-11,0,b,4\n2024-08-11,1,a,3\n")
    with pytest.raises(ValueError, match="missing"):
        parse_delhi(path)


def test_links_follow_traffic_and_skip_u_turns(tmp_path):
    path = tmp_path / "roads.csv"
    path.write_text("segment_id,start_node,end_node\na,1,2\nb,2,3\nc,2,1\nd,5,2\n")
    assert as_pairs(parse_links(path, ["a", "b", "c", "d"])) == {(0, 1), (3, 1), (3, 2)}


def as_pairs(links):
    return {tuple(link) for link in links.tolist()}


def test_messages_reach_only_connected_roads():
    x = torch.rand(2, 4, LAGS + 7)
    changed = x.clone()
    changed[:, 0] += 1
    neighbours = neighbour_lists(np.array([[0, 1], [2, 3]]), 4)
    for use_graph in (True, False):
        torch.manual_seed(0)
        model = RoadGraphNet(16, use_graph).eval()
        moved = (model(x, *neighbours) - model(changed, *neighbours)).abs().amax((0, 2)) > 1e-6
        assert moved.tolist() == [True, use_graph, False, False]


def test_graph_network_trains_and_keeps_its_starting_point(city):
    scale, links = road_scale(city.counts), np.array([[i, i + 1] for i in range(29)])
    x, y = make_samples(city, np.arange(LAGS - 1, 90), scale)
    base = fit_graph_network(x, y, scale, links, seed=0, max_steps=200)
    before = graph_forecast(base, x, scale, links)
    fit_graph_network(x, y, scale, links, seed=1, pretrained=base, max_steps=100)
    assert np.array_equal(before, graph_forecast(base, x, scale, links))
    true = y.reshape(-1, 30, HORIZON).transpose(0, 2, 1) * scale
    yesterday = same_hour_yesterday(city, np.arange(LAGS - 1, 90))
    assert np.abs(before - true).mean() < np.abs(yesterday - true).mean()

import socket
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("httpx")
testclient = pytest.importorskip("fastapi.testclient")

from api import app  # noqa: E402
from trafficflow.bengaluru import (  # noqa: E402
    both_directions,
    load_quarter,
    split_by_pair,
    usable_pairs,
)
from trafficflow.delhi import (  # noqa: E402
    HourlyCounts,
    RoadNet,
    load_delhi,
    make_samples,
    network_forecast,
    road_scale,
)
from trafficflow.serving import (  # noqa: E402
    forecast_road,
    load_flow_model,
    load_travel_time_model,
)

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="module")
def client():
    with testclient.TestClient(app) as client:
        yield client


def trip(client, **changes):
    query = {"origin": "Hudi", "destination": "Devasandra", "hour": 18} | changes
    return client.get("/bengaluru/travel-time", params=query)


def test_health_and_ward_list(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert len(client.get("/bengaluru/wards").json()) == 198


def test_answers_name_the_copy_that_served_them(client):
    assert client.get("/health").headers["X-Served-By"] == socket.gethostname()


def test_travel_time_has_a_sensible_range(client):
    evening, night = trip(client).json(), trip(client, hour=3).json()
    assert evening["low"] < evening["minutes"] < evening["high"]
    assert evening["minutes"] > night["minutes"]


def test_ward_names_ignore_case(client):
    assert trip(client, origin=" hudi ").json() == trip(client).json()


@pytest.mark.parametrize(
    ("changes", "status"),
    [({"origin": "Atlantis"}, 404), ({"destination": "Hudi"}, 422), ({"hour": 24}, 422)],
)
def test_bad_trips_are_refused(client, changes, status):
    assert trip(client, **changes).status_code == status


def test_forecast_covers_the_next_three_hours(client):
    body = {"last_reading": "2024-08-30T22:00:00", "last_24_hours": [100] * 24}
    reply = client.post("/delhi/forecast", json=body).json()
    assert [r["hour"] for r in reply] == [
        "2024-08-30T23:00:00",
        "2024-08-31T00:00:00",
        "2024-08-31T01:00:00",
    ]
    assert all(r["vehicles"] >= 0 for r in reply)


@pytest.mark.parametrize("history", [[1] * 23, [-1] * 24, []])
def test_bad_history_is_refused(client, history):
    body = {"last_reading": "2024-08-30T22:00:00", "last_24_hours": history}
    assert client.post("/delhi/forecast", json=body).status_code == 422


def test_single_road_matches_the_training_pipeline():
    rng, model = np.random.default_rng(0), RoadNet().eval()
    weekend = (np.arange(200) // 24) % 7 >= 5
    data = HourlyCounts(rng.uniform(0, 300, (200, 4)).astype("f4"), weekend)
    scale = road_scale(data.counts)
    for origin in (23, 100, 143):
        x, _ = make_samples(data, np.array([origin]), scale)
        expected = network_forecast(model, x, scale)[0, :, 2]
        window = data.counts[origin - 23 : origin + 1, 2].tolist()
        coming = weekend[origin + 1 : origin + 4].tolist()
        assert forecast_road(model, window, scale[2], origin % 24, coming) == pytest.approx(
            expected.tolist(), rel=1e-4
        )


@pytest.mark.skipif(not (ROOT / "data/delhi/counts.npz").exists(), reason="no dataset")
def test_served_delhi_model_beats_repeating_yesterday():
    data = load_delhi(ROOT / "data")
    scale, origins = road_scale(data.counts), np.arange(23, data.hours - 3)
    x, y = make_samples(data, origins, scale)
    pred = network_forecast(load_flow_model(ROOT / "checkpoints/api_delhi.pt"), x, scale)
    true = y.reshape(len(origins), -1, 3).transpose(0, 2, 1) * scale
    yesterday = x[:, :3].reshape(len(origins), -1, 3).transpose(0, 2, 1) * scale
    assert np.abs(pred - true).mean() < 0.85 * np.abs(yesterday - true).mean()


@pytest.mark.skipif(not (ROOT / "data/bengaluru/2018-4.npz").exists(), reason="no dataset")
def test_served_travel_times_match_measurements_on_hidden_pairs():
    minutes = load_quarter("2018-4", ROOT / "data")
    _, hidden = split_by_pair(usable_pairs(minutes), 0.8, np.random.default_rng(0))
    trips = both_directions(hidden)
    model = load_travel_time_model(ROOT / "checkpoints/api_bengaluru.pt")
    true, (low, high) = minutes[trips[:, 0], trips[:, 1]], model.predict_range(trips)
    known = np.isfinite(true)
    assert np.abs(model.predict(trips) - true)[known].mean() < 2
    xy = model.model.wards.xy
    distance = np.linalg.norm(xy[trips[:, 0]] - xy[trips[:, 1]], axis=1)
    short = known & (distance < 4)[:, None]
    for chosen in (known, short):
        assert ((true >= low) & (true <= high))[chosen].mean() > 0.8

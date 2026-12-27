import importlib.util
import json
import threading
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from trafficflow.delhi import HourlyCounts, RoadNet, make_samples, network_forecast, road_scale
from trafficflow.streaming import (
    Scoreboard,
    StreamForecaster,
    count_message,
    save_stream_model,
)

ROOT = Path(__file__).parent.parent
START = datetime(2024, 8, 20)  # a Tuesday
ROADS = ["a", "b", "c", "d"]


@pytest.fixture
def city():
    counts = np.random.default_rng(0).uniform(0, 300, (130, 4)).astype("f4")
    weekend = np.array([(START + timedelta(hours=h)).weekday() >= 5 for h in range(130)])
    data = HourlyCounts(counts, weekend)
    return data, road_scale(counts), RoadNet().eval()


def messages(data, hours):
    return [
        count_message(road, START + timedelta(hours=h), data.counts[h, i])
        for h in hours
        for i, road in enumerate(ROADS)
    ]


def forecaster(scale, model):
    return StreamForecaster(model, dict(zip(ROADS, scale.tolist())))


@pytest.mark.parametrize("batch", [1, 4, 7, 1000])
def test_stream_equals_offline_forecasts_for_any_batch_size(city, batch):
    data, scale, model = city
    stream, live, sent = forecaster(scale, model), {}, messages(data, range(130))
    for i in range(0, len(sent), batch):
        for made in stream.add(sent[i : i + batch]):
            live[made["road"], made["made_at"]] = made["next_hours"]
    origins = np.arange(23, 127)
    offline = network_forecast(model, make_samples(data, origins, scale)[0], scale)
    assert len(live) == (130 - 23) * 4
    for n, origin in enumerate(origins):
        hour = (START + timedelta(hours=int(origin))).isoformat()
        for i, road in enumerate(ROADS):
            assert live[road, hour] == pytest.approx(offline[n, :, i].tolist(), abs=0.05)


def test_repeated_and_late_messages_change_nothing(city):
    data, scale, model = city
    clean = forecaster(scale, model).add(messages(data, range(30)))
    noisy = messages(data, range(26)) + messages(data, range(10, 30))
    assert forecaster(scale, model).add(noisy) == clean


def test_a_missing_hour_restarts_the_history(city):
    data, scale, model = city
    stream = forecaster(scale, model)
    assert stream.add(messages(data, range(24)))
    assert not stream.add(messages(data, range(25, 48)))  # hour 24 never came
    assert len(stream.add(messages(data, [48]))) == 4


def test_scoreboard_waits_for_every_road_and_ignores_repeats():
    board, hour = Scoreboard(roads=2), START + timedelta(hours=1)

    def made(road, value):
        body = {"road": road, "made_at": START.isoformat(), "next_hours": [value, 0, 0]}
        return json.dumps(body).encode()

    assert board.add_forecast(made("a", 90)) is None
    assert board.add_count(count_message("a", hour, 100)) is None
    assert board.add_count(count_message("a", hour, 100)) is None
    assert board.add_forecast(made("b", 60)) is None
    score = board.add_count(count_message("b", hour, 50))
    assert (score["actual"], score["forecast"]) == (150, 150)
    assert score["error_percent"] == pytest.approx(100 * 20 / 150)
    assert board.add_count(count_message("b", hour, 50)) is None


def test_whole_pipeline_through_a_test_broker(city, tmp_path, monkeypatch):
    """Real Kafka protocol, using the small broker built into the client library."""
    kafka = pytest.importorskip("confluent_kafka")
    spec = importlib.util.spec_from_file_location("stream", ROOT / "scripts" / "stream.py")
    stream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stream)

    data, scale, model = city
    (tmp_path / "delhi").mkdir()
    counts = np.zeros((stream.FIRST_DAY * 24 + 130, 4), dtype="f4")
    counts[stream.FIRST_DAY * 24 :] = data.counts
    np.savez(tmp_path / "delhi" / "counts.npz", counts=counts, segments=np.array(ROADS))
    save_stream_model(model, scale, ROADS, tmp_path / "model.pt")
    monkeypatch.setattr(stream, "MODEL", tmp_path / "model.pt")

    broker = kafka.Producer({"bootstrap.servers": "unused", "test.mock.num.brokers": 1})
    server = next(iter(broker.list_topics(timeout=10).brokers.values()))
    server = f"{server.host}:{server.port}"
    stream.wait_for_topics(server)  # the test broker creates topics when asked about them
    stop = threading.Event()
    worker = threading.Thread(target=stream.forecast, args=(server, lambda: not stop.is_set()))
    stream.replay(server, tmp_path, hour_seconds=0, hours=40)
    worker.start()
    try:
        board = stream.watch(server, stop_after=16, timeout=60)
    finally:
        stop.set()
        worker.join(20)
    assert len(board.scored) == 16  # 40 hours, the first 24 only fill the history

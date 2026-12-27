import numpy as np
import pytest
import torch

from trafficflow.baselines import historical_average, last_value, linear_regression, targets
from trafficflow.data import TrafficData, WindowLoader, calendar_features, split_origins
from trafficflow.metrics import evaluate, mape
from trafficflow.models import MODEL_NAMES, build_model, load_checkpoint, transition_matrix
from trafficflow.training import fit


@pytest.fixture
def data():
    steps, sensors = 600, 4
    tod, dow = calendar_features(steps)
    flow = 100 + 50 * np.sin(2 * np.pi * tod / 288)[:, None] + 10 * np.arange(sensors)
    adjacency = np.zeros((sensors, sensors), dtype=np.float32)
    adjacency[0, 1] = adjacency[1, 2] = 1.0
    return TrafficData(flow.astype(np.float32), tod, dow, adjacency)


def test_calendar_starts_on_friday():
    tod, dow = calendar_features(289)
    assert (tod[0], dow[0]) == (0, 4)
    assert (tod[288], dow[288]) == (0, 5)


def test_split_targets_do_not_overlap():
    origins = split_origins(1000)
    labels = {k: {t + h for t in v for h in range(1, 13)} for k, v in origins.items()}
    assert max(labels["train"]) < min(labels["val"])
    assert max(labels["val"]) < min(labels["test"])
    assert max(labels["test"]) == 999


def test_window_targets_follow_history(data):
    data.flow = np.arange(600, dtype=np.float32)[:, None].repeat(4, 1)
    x, _, _, y = next(iter(WindowLoader(data, np.array([50]))))
    assert x[0, -1, 0] == 50 and y[0, 0, 0] == 51
    assert x.shape == y.shape == (1, 12, 4)


def test_historical_average_ignores_future(data):
    origins = np.arange(400, 420)
    before = historical_average(data, 300, origins)
    data.flow[300:] = 9999
    assert np.array_equal(before, historical_average(data, 300, origins))


def test_linear_regression_beats_last_value(data):
    train, test = np.arange(11, 300), np.arange(320, 500)
    true = targets(data, test)
    linear = evaluate(linear_regression(data, train, test), true)["average"]["mae"]
    assert linear < evaluate(last_value(data, test), true)["average"]["mae"]


def test_mape_skips_zero_counts():
    assert mape(np.array([5.0, 110.0]), np.array([0.0, 100.0])) == pytest.approx(10)


def test_transition_matrix_rows():
    rows = transition_matrix(torch.tensor([[1.0, 3.0], [0.0, 0.0]])).sum(1)
    assert rows.tolist() == [1.0, 0.0]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_shape(name, data):
    model = build_model(name, 100.0, 30.0, data.adjacency)
    out = model(torch.rand(2, 12, 4), torch.tensor([0, 287]), torch.tensor([0, 6]))
    assert out.shape == (2, 12, 4)


def test_only_the_graph_model_mixes_sensors(data):
    x = torch.rand(1, 12, 4) * 100
    changed = x.clone()
    changed[:, :, 1] += 50
    time = torch.tensor([3]), torch.tensor([3])
    for name, mixes in [("gru", False), ("stnet_nograph", False), ("stgraphnet", True)]:
        torch.manual_seed(0)
        model = build_model(name, 50.0, 30.0, data.adjacency).eval()
        moved = (model(x, *time) - model(changed, *time))[:, :, 0].abs().max().item()
        assert (moved > 1e-6) == mixes, name


def test_fit_and_reload(tmp_path, data):
    path = tmp_path / "model.pt"
    model, history = fit("stgraphnet", data, epochs=2, checkpoint=path, log=lambda _: None)
    inputs = torch.rand(1, 12, 4) * 100, torch.tensor([5]), torch.tensor([2])
    assert len(history) == 2
    assert torch.allclose(model(*inputs), load_checkpoint(path)(*inputs), atol=1e-4)

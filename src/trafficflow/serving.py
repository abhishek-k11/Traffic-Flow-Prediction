"""Save trained models as single files, and load them without any dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .bengaluru import Wards
from .delhi import HORIZON, LAGS, HourlyCounts, RoadNet, make_samples, network_forecast
from .sparse_models import ConformalRange, DistanceModel, WardGraphNetwork, _WardNet


def save_travel_time_model(model: ConformalRange, path: str | Path) -> None:
    network = model.model
    arrays = {
        "xy": network.wards.xy,
        "adjacency": network.wards.adjacency,
        "coefs": network.base.coefs,
        "x_mean": network.x_mean,
        "x_std": network.x_std,
        "margin": model.margin,
        "error_coefs": model.error_coefs,
    }
    torch.save(
        {
            "names": network.wards.names,
            "level": model.level,
            "distance_limits": model.distance_limits,
            "scale": network.scale,
            "state": network.net.state_dict(),
            **{key: torch.from_numpy(np.asarray(value)) for key, value in arrays.items()},
        },
        path,
    )


def load_travel_time_model(path: str | Path) -> ConformalRange:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    wards = Wards(saved["names"], saved["xy"].numpy(), saved["adjacency"].numpy(), [])
    network = WardGraphNetwork(wards)
    network.base = DistanceModel(wards)
    network.base.coefs = saved["coefs"].numpy()
    network.x_mean, network.x_std = saved["x_mean"].numpy(), saved["x_std"].numpy()
    network.scale = saved["scale"]
    network.net = _WardNet(saved["adjacency"], len(network.x_mean), use_graph=True)
    network.net.load_state_dict(saved["state"])
    network.net.eval()
    model = ConformalRange(network, saved["level"])
    model.margin, model.error_coefs = saved["margin"].numpy(), saved["error_coefs"].numpy()
    model.distance_limits = saved["distance_limits"]
    return model


def save_flow_model(model: RoadNet, path: str | Path) -> None:
    torch.save(model.state_dict(), path)


def load_flow_model(path: str | Path) -> RoadNet:
    model = RoadNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def forecast_road(
    model: RoadNet, last_24_hours: list[float], average: float, last_hour: int, weekend: list[bool]
) -> list[float]:
    """Next three hourly counts for one road.

    ``last_hour`` is the hour of day of the newest reading, ``weekend`` says for each of
    the three coming hours whether it falls on a weekend.
    """
    # Reuse make_samples, so the inputs here cannot drift apart from those in training.
    hours = last_hour + 24 + 1 + HORIZON
    counts, flags = np.zeros((hours, 1), dtype=np.float32), np.zeros(hours, dtype=bool)
    origin = last_hour + 24
    counts[origin - LAGS + 1 : origin + 1, 0] = last_24_hours
    flags[origin + 1 :] = weekend
    scale = np.array([max(average, 1.0)], dtype=np.float32)
    x, _ = make_samples(HourlyCounts(counts, flags), np.array([origin]), scale)
    return network_forecast(model, x, scale)[0, :, 0].tolist()

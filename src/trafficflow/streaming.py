"""Live-style forecasting: road counts arrive one message at a time.

Nothing here depends on Kafka. ``scripts/stream.py`` connects these pieces to it.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import numpy as np
import torch

from .delhi import HORIZON, LAGS, RoadNet, network_forecast

COUNTS_TOPIC = "delhi.counts"
FORECASTS_TOPIC = "delhi.forecasts"


def save_stream_model(model: RoadNet, scale: np.ndarray, segments: list[str], path) -> None:
    """Store the network with each road's usual count, which its inputs are divided by."""
    averages = {road: float(value) for road, value in zip(segments, scale)}
    torch.save({"state": model.state_dict(), "averages": averages}, path)


def load_stream_model(path) -> tuple[RoadNet, dict[str, float]]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = RoadNet()
    model.load_state_dict(saved["state"])
    return model.eval(), saved["averages"]


def count_message(road: str, hour: datetime, count: float) -> bytes:
    return json.dumps({"road": road, "hour": hour.isoformat(), "count": float(count)}).encode()


def window_inputs(windows: np.ndarray, newest: list[datetime], scale: np.ndarray) -> np.ndarray:
    """Network inputs for roads that may be at different hours. Same layout as make_samples."""
    angle = 2 * np.pi * np.array([t.hour for t in newest]) / 24
    weekend = [
        [(t + timedelta(hours=h)).weekday() >= 5 for h in range(1, HORIZON + 1)] for t in newest
    ]
    calendar = [np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)]
    return np.column_stack([windows / scale[:, None], *calendar, np.array(weekend)]).astype("f4")


class StreamForecaster:
    """Remembers the last 24 hours of every road and forecasts whenever a new hour arrives.

    Safe against what a message queue can do: a repeated or late message is ignored, and a
    missing hour restarts that road's history, because a gap would shift every input.
    """

    def __init__(self, model: RoadNet, averages: dict[str, float]):
        self.model, self.averages = model, averages
        self.history: dict[str, list[float]] = {}
        self.newest: dict[str, datetime] = {}

    def add(self, messages: list[bytes]) -> list[dict]:
        """Take in count messages and return the forecasts they made possible."""
        forecasts, ready = [], {}
        for message in messages:
            reading = json.loads(message)
            road, hour = reading["road"], datetime.fromisoformat(reading["hour"])
            last = self.newest.get(road)
            if road not in self.averages or (last is not None and hour <= last):
                continue
            if road in ready:  # a second hour for this road: forecast the first one now
                forecasts += self._forecast(ready)
                ready = {}
            if last is None or hour - last != timedelta(hours=1):
                self.history[road] = []
            self.history[road] = (self.history[road] + [reading["count"]])[-LAGS:]
            self.newest[road] = hour
            if len(self.history[road]) == LAGS:
                ready[road] = hour
        return forecasts + self._forecast(ready)

    def _forecast(self, ready: dict[str, datetime]) -> list[dict]:
        if not ready:
            return []
        roads, hours = list(ready), list(ready.values())
        windows = np.array([self.history[road] for road in roads], dtype=np.float32)
        scale = np.array([self.averages[road] for road in roads], dtype=np.float32)
        counts = network_forecast(self.model, window_inputs(windows, hours, scale), scale)[0]
        return [
            {"road": road, "made_at": hour.isoformat(), "next_hours": counts[:, i].tolist()}
            for i, (road, hour) in enumerate(zip(roads, hours))
        ]


class Scoreboard:
    """Compares one-hour-ahead forecasts with the counts that arrive later."""

    def __init__(self, roads: int):
        self.roads = roads
        self.actual: dict[datetime, dict[str, float]] = {}
        self.forecast: dict[datetime, dict[str, float]] = {}
        self.scored: set[datetime] = set()
        self.total_error = self.total_traffic = 0.0

    def add_count(self, message: bytes) -> dict | None:
        reading = json.loads(message)
        hour = datetime.fromisoformat(reading["hour"])
        return self._put(self.actual, hour, reading["road"], reading["count"])

    def add_forecast(self, message: bytes) -> dict | None:
        made = json.loads(message)
        hour = datetime.fromisoformat(made["made_at"]) + timedelta(hours=1)
        return self._put(self.forecast, hour, made["road"], made["next_hours"][0])

    def _put(self, table, hour, road, value) -> dict | None:
        """Returns the score of an hour once every road has both numbers."""
        if hour in self.scored:
            return None
        table.setdefault(hour, {})[road] = value
        actual, forecast = self.actual.get(hour, {}), self.forecast.get(hour, {})
        if len(actual) < self.roads or len(forecast) < self.roads:
            return None
        error = sum(abs(forecast[r] - actual[r]) for r in actual)
        traffic = sum(actual.values())
        self.total_error += error
        self.total_traffic += traffic
        self.scored.add(hour)
        del self.actual[hour], self.forecast[hour]
        return {
            "hour": hour,
            "actual": traffic,
            "forecast": sum(forecast.values()),
            "error_percent": 100 * error / max(traffic, 1),
            "running_error_percent": 100 * self.total_error / max(self.total_traffic, 1),
        }

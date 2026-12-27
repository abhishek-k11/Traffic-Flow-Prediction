"""Festivals and rain as extra inputs for the Delhi forecasts."""

from __future__ import annotations

import json
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np

from .delhi import DELHI_DAYS, DELHI_START, HOLIDAYS, HORIZON, HourlyCounts

RAIN_URL = (
    "https://archive-api.open-meteo.com/v1/archive?latitude=28.61&longitude=77.23"
    f"&start_date={DELHI_START}&end_date={DELHI_START + timedelta(days=DELHI_DAYS - 1)}"
    "&hourly=precipitation&timezone=Asia%2FKolkata"
)


def with_holidays(data: HourlyCounts) -> HourlyCounts:
    """Mark public holidays as weekend days, so models can treat them alike."""
    rest = data.weekend.copy()
    for holiday in HOLIDAYS:
        day = (holiday - DELHI_START).days
        rest[day * 24 : (day + 1) * 24] = True
    return HourlyCounts(data.counts, rest)


def parse_rain(path: str | Path) -> np.ndarray:
    """Hourly rain in mm from an Open-Meteo reply, checked to line up with the counts."""
    hourly = json.loads(Path(path).read_text())["hourly"]
    start = datetime.combine(DELHI_START, time())
    expected = [(start + timedelta(hours=h)).isoformat("T", "minutes") for h in range(480)]
    if hourly["time"] != expected:
        raise ValueError("rain data does not cover the same hours as the traffic counts")
    rain = np.array(hourly["precipitation"], dtype=np.float32)
    if not np.isfinite(rain).all():
        raise ValueError("rain data has gaps")
    return rain


def rain_inputs(rain: np.ndarray, origins: np.ndarray, roads: int) -> np.ndarray:
    """Rain over the last three hours, then in each hour being forecast.

    Future rain is the recorded value, as if the weather forecast were perfect. Any gain is
    therefore a best case.
    """
    recent = rain[origins[:, None] + np.arange(-2, 1)].sum(1, keepdims=True)
    coming = rain[origins[:, None] + np.arange(1, HORIZON + 1)]
    return np.repeat(np.concatenate([recent, coming], axis=1), roads, axis=0)


def relative_traffic(data: HourlyCounts) -> np.ndarray:
    """City-wide count each hour, divided by the usual count for that hour and day type.

    "Usual" is the median of the other days of the same type. Holidays are left out of it.
    """
    total = data.counts.sum(1).reshape(-1, 24)
    weekend = data.weekend.reshape(-1, 24)[:, 0]
    holiday = np.zeros(len(total), dtype=bool)
    holiday[[(d - DELHI_START).days for d in HOLIDAYS]] = True
    ratio = np.empty_like(total)
    for day in range(len(total)):
        similar = (weekend == weekend[day]) & ~holiday
        similar[day] = False
        ratio[day] = total[day] / np.median(total[similar], axis=0)
    return ratio.reshape(-1)

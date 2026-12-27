import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from trafficflow.delhi import DELHI_START, HOLIDAYS, HourlyCounts
from trafficflow.events import parse_rain, rain_inputs, relative_traffic, with_holidays

HOURS = np.arange(480)


@pytest.fixture
def city():
    """Same traffic every day, except that everything halves on Independence Day."""
    counts = (10.0 + HOURS % 24)[:, None] * np.ones((1, 3))
    counts[96:120] /= 2
    return HourlyCounts(counts, (HOURS // 24 + 6) % 7 >= 5)


def write_rain(path, hours=480):
    start = datetime(DELHI_START.year, DELHI_START.month, DELHI_START.day)
    times = [(start + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(hours)]
    path.write_text(json.dumps({"hourly": {"time": times, "precipitation": [0.5] * hours}}))
    return path


def test_holiday_dates_match_the_official_calendar():
    calendar = pytest.importorskip("holidays").India(subdiv="DL", years=2024)
    assert set(HOLIDAYS) == {d for d in calendar if d.month == 8 and d.day >= 11}


def test_holidays_become_rest_days(city):
    rest = with_holidays(city).weekend
    assert rest[96:120].all() and rest[360:384].all()
    assert rest.sum() == city.weekend.sum() + 48


def test_relative_traffic_finds_the_quiet_day(city):
    by_day = relative_traffic(city).reshape(-1, 24)
    assert by_day[4] == pytest.approx(0.5)
    assert np.delete(by_day, 4, axis=0) == pytest.approx(1.0)


def test_rain_must_cover_the_same_hours(tmp_path):
    assert len(parse_rain(write_rain(tmp_path / "a.json"))) == 480
    with pytest.raises(ValueError, match="same hours"):
        parse_rain(write_rain(tmp_path / "b.json", hours=479))


def test_rain_inputs_line_up():
    x = rain_inputs(HOURS.astype(float), np.array([10, 20]), roads=2)
    assert x.tolist() == [[27, 11, 12, 13]] * 2 + [[57, 21, 22, 23]] * 2

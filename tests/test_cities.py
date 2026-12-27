import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from trafficflow.cities import load_city, parse_areas, survey_areas

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from india_cities import AHEAD, LAGS, congestion, history_samples  # noqa: E402


def square(area, x, y, kind="Polygon", size=0.01):
    ring = [[x, y], [x + size, y], [x + size, y + size], [x, y + size], [x, y]]
    shape = [ring] if kind == "Polygon" else [[ring]]
    return {
        "properties": {"MOVEMENT_ID": str(area), "DISPLAY_NAME": f"area {area}"},
        "geometry": {"type": kind, "coordinates": shape},
    }


@pytest.fixture
def collection():
    # Out of order, and both kinds of shape that appear in the files.
    return {"features": [square(2, 72.01, 19.0, "MultiPolygon"), square(1, 72.0, 19.0)]}


def test_areas_are_ordered_and_placed_in_kilometres(collection):
    areas, origin = parse_areas(collection)
    assert areas.names == ["area 1", "area 2"]
    assert np.allclose(origin, [72.01, 19.005])
    gap = areas.xy[1] - areas.xy[0]
    assert np.allclose(gap, [0.01 * 111.32 * np.cos(np.radians(19.005)), 0], atol=1e-6)
    assert areas.adjacency[0, 1] == areas.adjacency[1, 0] == 1


def test_city_is_read_from_the_archive_and_missing_hours_stay_empty(tmp_path, collection):
    (tmp_path / "india").mkdir()
    rows = "sourceid,dstid,hod,mean_travel_time,standard_deviation_travel_time\n2,1,18,600,1\n"
    with zipfile.ZipFile(tmp_path / "india" / "uber.zip", "w") as z:
        z.writestr("uber/shapefile/kolkata_wards.json", json.dumps(collection))
        z.writestr("uber/movement/kolkata-wards-2019-3-OnlyWeekdays-HourlyAggregate.csv", rows)
    for _ in range(2):  # the second time comes from the saved copy
        _, minutes = load_city("Kolkata", data_dir=tmp_path)
        assert minutes.shape == (2, 2, 24)
        assert minutes[1, 0, 18] == 10
        assert np.isfinite(minutes).sum() == 1


def test_survey_areas_keep_their_number_and_spread_out():
    xy = np.random.default_rng(0).uniform(0, 30, (300, 2))
    pool = np.arange(0, 300, 2)
    width = {}
    for places in (1, 10):
        runs = [survey_areas(xy, pool, 10, places, np.random.default_rng(s)) for s in range(20)]
        assert all(len(set(run)) == 10 and np.isin(run, pool).all() for run in runs)
        width[places] = np.mean([xy[run].std(0).mean() for run in runs])
    assert width[1] < width[10] / 2
    with pytest.raises(ValueError):
        survey_areas(xy, pool, 10, 3, np.random.default_rng(0))


def test_history_uses_only_earlier_hours(collection):
    areas, _ = parse_areas(collection)
    minutes = np.broadcast_to(np.arange(1.0, 25.0), (2, 2, 24)).copy()
    x, y, level = history_samples(areas, minutes, np.array([[0, 1]]))
    now, ahead = x[:, -2], x[:, -1]
    assert np.array_equal(y, now + ahead + 1)  # hour h holds the value h + 1
    assert np.allclose(x[:, LAGS - 1] * level, now + 1)  # the newest input is the current hour
    assert ahead.max() == AHEAD and (now + ahead).max() == 23


def test_congestion_compares_with_the_night(collection):
    areas, _ = parse_areas(collection)
    minutes = np.full((2, 2, 24), 10.0)
    minutes[..., 18] = 25
    result = congestion(areas, minutes)
    assert result["ratio_by_hour"][18] == 2.5 and result["worst_hour"] == 18
    assert result["complete_trips"] == 2

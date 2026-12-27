import json

import numpy as np

from trafficflow.maps import NO_DATA, keep_left, ramp_colors, ward_polygons


def test_ramp_runs_light_to_dark_and_marks_missing():
    low, high, above, missing = ramp_colors([0, 10, 99, np.nan], 0, 10)
    assert sum(low) > sum(high) and high == above and missing == NO_DATA


def test_opposite_directions_are_drawn_apart():
    west, east = [77.21, 28.60], [77.22, 28.60]
    eastbound, westbound = keep_left(np.array([west + east, east + west]))
    assert eastbound[1] > 28.60 > westbound[1]  # left of an eastbound road is north


def test_ward_polygons_follow_ward_order(tmp_path):
    def ward(number, polygons):
        return {
            "properties": {"MOVEMENT_ID": str(number)},
            "geometry": {"coordinates": [[[[number, 0], [number, 1]]]] * polygons},
        }

    path = tmp_path / "wards.json"
    path.write_text(json.dumps({"features": [ward(2, 1), ward(1, 2)]}))
    assert [(p["ward"], p["outline"][0][0]) for p in ward_polygons(path)] == [
        (0, 1),
        (0, 1),
        (1, 2),
    ]

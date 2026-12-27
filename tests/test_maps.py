import json

import numpy as np

from trafficflow.maps import NO_DATA, join_roads, keep_left, ramp_colors, ward_polygons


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


def test_joined_roads_keep_every_road_once_and_in_driving_order():
    # 2 -> 0 -> 1, then 1 splits into 3 and 4. Roads 5 and 6 form a closed loop.
    links = np.array([[2, 0], [0, 1], [1, 3], [1, 4], [5, 6], [6, 5]])
    groups = [g.tolist() for g in join_roads(links, 7)]
    assert [2, 0, 1] in groups and [3] in groups and [4] in groups and [5, 6] in groups
    assert sorted(sum(groups, [])) == list(range(7))

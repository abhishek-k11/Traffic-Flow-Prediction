import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from delhi_spread import TRAINING_ROADS, groups_of_roads  # noqa: E402


def test_more_places_keep_the_number_of_roads_and_cover_more_ground():
    rng = np.random.default_rng(0)
    middle = rng.uniform(0, 20, (6000, 2))
    pool = np.sort(rng.permutation(6000)[:4000])
    spread = {}
    for places in (1, 10, 90):
        roads = groups_of_roads(middle, pool, places, np.random.default_rng(1))
        assert len(roads) == len(set(roads.tolist())) == TRAINING_ROADS
        assert np.isin(roads, pool).all()
        spread[places] = middle[roads].std(0).mean()
    assert spread[1] < spread[10] < 7 and spread[1] < spread[90]

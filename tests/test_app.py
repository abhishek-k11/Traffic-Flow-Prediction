"""Runs the real app. Skipped where Streamlit or the datasets are not present."""

import json
from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
ROOT = Path(__file__).parent.parent
NEEDED = ["bengaluru/2018-4.npz", "bengaluru/wards.json"]
pytestmark = pytest.mark.skipif(
    not all((ROOT / "data" / name).exists() for name in NEEDED), reason="datasets not downloaded"
)


def map_centre(app):
    view = json.loads(app.get("deck_gl_json_chart")[0].proto.json)["initialViewState"]
    return view["latitude"], view["longitude"]


def test_every_page_opens():
    app = testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not app.exception and len(app.metric) == 3
    assert any("https://asterwoin.com/" in h.proto.body for h in app.get("html"))  # author's logo
    assert map_centre(app) == pytest.approx((28.565, 77.215), abs=0.01)  # latitude, longitude
    whole = app.metric[1].value
    app.segmented_control[1].set_value("South").run()
    assert not app.exception and app.metric[1].value != whole
    for page in ("Bengaluru", "Findings"):
        app.segmented_control[0].set_value(page).run()
        assert not app.exception, page
        if page.startswith("Bengaluru"):
            assert map_centre(app) == pytest.approx((12.97, 77.59), abs=0.02)

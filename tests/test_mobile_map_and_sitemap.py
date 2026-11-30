import xml.etree.ElementTree as ET
from pathlib import Path

from app import app


ROOT = Path(__file__).resolve().parents[1]


def test_mobile_map_layer_groups_use_compact_accessible_rail():
    html = app.test_client().get("/map").get_data(as_text=True)
    css = (ROOT / "static" / "css" / "stayready.css").read_text(encoding="utf-8")

    assert 'class="sr-map-layer-groups" role="region"' in html
    assert 'aria-label="Map layer groups"' in html
    assert "scroll-snap-type: inline proximity" in css
    assert "overflow-x: auto" in css
    assert "flex: 0 0 min(78vw, 250px)" in css


def test_sitemap_contains_each_real_static_hazard_guide_only_once():
    response = app.test_client().get("/sitemap.xml")
    root = ET.fromstring(response.data)
    namespace = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locations = [node.text for node in root.findall("sm:url/sm:loc", namespace)]
    expected_hazards = {
        "dam-failure",
        "drought",
        "earthquake",
        "flood",
        "landslide",
        "sea-level-rise",
        "severe-weather-high-wind-and-extreme-heat",
        "tsunami-seiche",
        "wildfire",
    }

    for slug in expected_hazards:
        url = f"https://stayreadynow.org/hazards/{slug}"
        assert locations.count(url) == 1
        assert app.test_client().get(f"/hazards/{slug}").status_code == 200

    assert not any("risk_summary" in location for location in locations)


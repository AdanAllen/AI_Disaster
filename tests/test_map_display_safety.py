"""Regression contracts for misleading map states found in resident audit."""
from app import app


def test_unknown_zip_has_no_fabricated_boundary():
    response = app.test_client().get("/api/zip-boundary/00000")
    assert response.status_code == 200
    assert response.get_json()["features"] == []
from testing_utils import set_test_resident_state


def test_unsaved_map_identifies_example_instead_of_resident_location():
    html = app.test_client().get('/map').get_data(as_text=True)
    assert 'Example area · Oakland 94601' in html
    assert 'No address selected' in html
    assert 'Layer visibility is not an address result' in html


def test_saved_location_is_not_labeled_checked_by_opening_map():
    client = app.test_client()
    set_test_resident_state(client, {
        'address': 'Oakland City Hall, Oakland, CA 94612',
        'zip_code': '94612', 'lat': 37.8053, 'lon': -122.2725,
        'location_mode': 'address',
    })
    html = client.get('/map').get_data(as_text=True)
    strip = html.split('class="sr-map-status-strip"', 1)[1].split('class="sr-map-stage"', 1)[0]
    assert 'Location selected' in strip
    assert 'Address point checked' not in strip
    assert 'Example area' not in strip


def test_missing_boundary_cannot_draw_an_invented_polygon():
    html = app.test_client().get('/map').get_data(as_text=True)
    loader = html.split('function loadZipBoundary()', 1)[1].split('// Toggle layer visibility', 1)[0]
    assert 'L.polygon' not in loader
    assert 'zipBounds' not in loader
    assert "finishLayerLoad('zip', 'unavailable'" in loader
    assert 'if (!response.ok)' in loader
    assert '!data.features.length' in loader

import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from geospatial.adapters.local_geojson import LocalGeoJSONAdapter, _load_validated_layer
from geospatial.registry import get_default_registry
from geospatial.models import GeoPoint
from geospatial.streaming_geojson import scan_polygon_features_at_point
from hazard_engine import (
    _LOCATION_CHECK_CACHE,
    _LOCATION_CHECK_CACHE_MAX_ENTRIES,
    _collect_location_checks,
    build_hazard_results,
    clear_location_check_cache,
)
from app import app, load_geojson_file
from pydantic_models import LocationResult
from testing_utils import set_test_resident_state


BASE_DIR = Path(__file__).resolve().parents[1]


class StaticLayerCacheTests(unittest.TestCase):
    def setUp(self):
        _load_validated_layer.cache_clear()

    def test_cached_static_layer_returns_identical_evidence(self):
        dataset = get_default_registry().get("calfire_fhsz_local")
        adapter = LocalGeoJSONAdapter(BASE_DIR)
        point = GeoPoint(lat=37.79, lon=-122.19)
        first = adapter.check_point(dataset, point).model_dump(mode="json")
        second = adapter.check_point(dataset, point).model_dump(mode="json")
        first.pop("checked_at")
        second.pop("checked_at")
        first["validation"].pop("checked_at")
        second["validation"].pop("checked_at")
        self.assertEqual(first, second)
        self.assertGreaterEqual(_load_validated_layer.cache_info().hits, 1)
        # The cache holds only file identity metadata, never parsed polygons or
        # original GeoJSON feature dictionaries.
        self.assertNotIn("prepared", _load_validated_layer(
            str(BASE_DIR / dataset.local_path),
            (BASE_DIR / dataset.local_path).stat().st_mtime_ns,
            (BASE_DIR / dataset.local_path).stat().st_size,
            dataset.sha256,
            dataset.record_count,
            dataset.source_crs,
        ))

    def test_public_geojson_loader_reuses_static_parse(self):
        load_geojson_file.cache_clear()
        first = load_geojson_file("countbound.geojson")
        second = load_geojson_file("countbound.geojson")
        self.assertEqual(first, second)
        self.assertGreaterEqual(load_geojson_file.cache_info().hits, 1)

    def test_large_address_layers_use_the_committed_point_index(self):
        scan = scan_polygon_features_at_point(
            BASE_DIR / "static" / "FireResponsibilityAreas.geojson",
            latitude=37.78888178915282,
            longitude=-122.17908576187834,
        )
        self.assertTrue(scan.get("indexed"))
        self.assertNotIn("error", scan)

    def test_large_unindexed_layer_fails_closed_instead_of_full_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "large.geojson"
            with path.open("wb") as destination:
                destination.truncate(4_000_001)
            scan = scan_polygon_features_at_point(
                path,
                latitude=37.78,
                longitude=-122.18,
            )
        self.assertEqual(scan, {"error": "spatial_index"})


class LocationCheckCacheTests(unittest.TestCase):
    def setUp(self):
        clear_location_check_cache()

    @patch("hazard_engine.check_cgs_layers")
    @patch("hazard_engine.check_fault_layer")
    @patch("hazard_engine.check_wildfire_layer")
    @patch("hazard_engine.check_flood_layer")
    def test_duplicate_location_checks_are_reused(
        self,
        flood,
        wildfire,
        fault,
        cgs,
    ):
        flood.return_value = {
            "checked": True,
            "data_status": "not_in_layer",
            "inside": False,
            "layers": [],
        }
        wildfire.return_value = {
            "checked": True,
            "data_status": "not_in_layer",
            "inside": False,
            "layers": [],
        }
        fault.return_value = {
            "checked": True,
            "data_status": "checked",
            "near": False,
            "layers": [],
            "nearest_layer": {},
        }
        cgs.return_value = []

        first = _collect_location_checks(37.790001, -122.190001)
        second = _collect_location_checks(37.790001, -122.190001)
        self.assertEqual(first, second)
        self.assertEqual(flood.call_count, 1)
        self.assertEqual(wildfire.call_count, 1)
        self.assertEqual(fault.call_count, 1)
        self.assertEqual(cgs.call_count, 2)

        _collect_location_checks(37.790002, -122.190002)
        self.assertEqual(flood.call_count, 2)
        self.assertEqual(wildfire.call_count, 2)

    @patch("hazard_engine.check_dam_inundation", return_value={})
    @patch("hazard_engine.check_cgs_layers", return_value=[])
    @patch("hazard_engine.check_fault_layer", return_value={"data_status": "checked"})
    @patch("hazard_engine.check_wildfire_layer", return_value={"data_status": "checked"})
    @patch("hazard_engine.check_flood_layer", return_value={"data_status": "checked"})
    def test_location_cache_is_bounded(self, *_checks):
        for offset in range(_LOCATION_CHECK_CACHE_MAX_ENTRIES + 5):
            _collect_location_checks(37.5 + offset / 100_000, -122.2)
        self.assertLessEqual(
            len(_LOCATION_CHECK_CACHE),
            _LOCATION_CHECK_CACHE_MAX_ENTRIES,
        )

    @patch("hazard_engine.check_cgs_layers", return_value=[])
    @patch("hazard_engine.check_fault_layer")
    @patch("hazard_engine.check_wildfire_layer")
    @patch("hazard_engine.check_flood_layer")
    def test_cached_checks_do_not_change_hazard_output(
        self,
        flood,
        wildfire,
        fault,
        _cgs,
    ):
        flood.return_value = {
            "checked": True,
            "data_status": "not_in_layer",
            "inside": False,
            "layers": [],
        }
        wildfire.return_value = {
            "checked": True,
            "data_status": "not_in_layer",
            "inside": False,
            "layers": [],
        }
        fault.return_value = {
            "checked": True,
            "data_status": "checked",
            "near": False,
            "layers": [],
            "nearest_layer": {},
        }
        location = LocationResult(
            input_address="Test address",
            formatted_address="Test address, Oakland, California",
            lat=37.79,
            lon=-122.19,
            city="Oakland",
            county="Alameda County",
            zip_code="94619",
        )
        hazards = [
            {"name": "Flood", "slug": "flood", "priority_score": 5},
            {"name": "Wildfire", "slug": "wildfire", "priority_score": 5},
            {"name": "Earthquake", "slug": "earthquake", "priority_score": 5},
        ]
        first = [
            result.model_dump(mode="json")
            for result in build_hazard_results(hazards, location, {})
        ]
        second = [
            result.model_dump(mode="json")
            for result in build_hazard_results(hazards, location, {})
        ]
        self.assertEqual(first, second)


class MapPerformanceTests(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        self.client = app.test_client()

    @patch("app.get_all_hazards")
    def test_map_keeps_layer_controls_without_running_hazard_checks(self, hazards):
        html = self.client.get("/map").get_data(as_text=True)
        for label in (
            "Wildfire Zones",
            "Flood Zones",
            "Fault Lines",
            "CGS Alquist-Priolo Fault Zones",
            "CGS Liquefaction Zones",
            "CGS Earthquake-Induced Landslide Zones",
            "CGS Tsunami Hazard Areas",
        ):
            self.assertIn(label, html)
        self.assertIn("Layers load when you turn them on", html)
        self.assertIn("const requestedLayerMap", html)
        self.assertNotIn("highestScore", html)
        hazards.assert_not_called()

    def test_wildfire_map_response_is_filtered(self):
        set_test_resident_state(self.client, {
            "zip_code": "94619",
            "lat": 37.79,
            "lon": -122.19,
        })
        response = self.client.get(
            "/api/wildfire-zones?zip=94619&lat=37.79&lon=-122.19"
        )
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(payload["filtered"])
        self.assertEqual(payload["feature_count"], len(payload["features"]))
        self.assertLess(len(json.dumps(payload)), 9_000_000)

    @patch("app.load_geojson_file")
    def test_flood_map_response_uses_processed_zip_slice_only(self, raw_loader):
        set_test_resident_state(self.client, {
            "zip_code": "94501",
            "lat": 37.754029,
            "lon": -122.24918,
            "location_mode": "address",
        })
        response = self.client.get(
            "/api/flood-zones?zip=94501&lat=37.754029&lon=-122.24918"
        )
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(payload["filtered"])
        # The current official 06001C edition contains 135 clipped features for
        # 94501. Keep a bounded performance guard without pinning the old snapshot.
        self.assertLessEqual(payload["feature_count"], 160)
        self.assertEqual(payload["address_match_status"], "not_checked")
        self.assertLess(len(response.data), 3_000_000)
        raw_loader.assert_not_called()

    def test_missing_flood_zip_slice_returns_safe_empty_collection(self):
        response = self.client.get("/api/flood-zones?zip=99999")
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["features"], [])
        self.assertEqual(payload["data_status"], "data_unavailable")
        self.assertIn("map is still usable", payload["message"])


if __name__ == "__main__":
    unittest.main()

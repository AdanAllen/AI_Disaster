import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import app, load_geojson_file
from geospatial.registry import get_default_registry
from geospatial.service import GeospatialEvidenceService
from hazard_engine import (
    _collect_location_checks,
    check_fault_layer,
    check_wildfire_layer,
    clear_location_check_cache,
)
from security_utils import reset_rate_limits


BASE_DIR = Path(__file__).resolve().parents[1]
VERIFIED_ONLY_ENV = "STAYREADY_REQUIRE_VERIFIED_DATASETS"


def publishable_decision(dataset_id):
    return {
        "dataset_id": dataset_id,
        "dataset_version": "test-version",
        "dataset_review_status": "provisional",
        "publication_status": "official_source",
        "publishable": True,
        "source_agency": "Test agency",
        "source_url": "https://example.gov/source",
        "message": "Agency data.",
    }


class DatasetPublicationPolicyTests(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        self.client = app.test_client()
        reset_rate_limits()
        clear_location_check_cache()
        load_geojson_file.cache_clear()

    def tearDown(self):
        clear_location_check_cache()
        load_geojson_file.cache_clear()

    def test_deployed_agency_sources_are_available_without_human_review(self):
        service = GeospatialEvidenceService(project_root=BASE_DIR)
        with patch.dict(os.environ, {"DEPLOYMENT_ENV": "production", VERIFIED_ONLY_ENV: "1"}):
            for dataset in service.registry.all():
                decision = service.publication_decision(dataset.dataset_id)
                self.assertTrue(decision["publishable"], dataset.dataset_id)
                self.assertEqual(decision["publication_status"], "official_source")

            response = self.client.get("/api/fault-lines").get_json()
            self.assertEqual(response["data_status"], "checked")
            self.assertGreater(response["feature_count"], 0)

            flood = self.client.get("/api/flood-zones?zip=94612").get_json()
            self.assertEqual(flood["data_status"], "checked")
            self.assertGreater(flood["feature_count"], 0)

            raw = self.client.get("/static/FldHaz.geojson")
            processed = self.client.get("/static/processed/flood_by_zip/94612.geojson")
            self.assertEqual(raw.status_code, 404)
            self.assertEqual(processed.status_code, 404)

    def test_retired_and_untraceable_layers_skip_the_adapter(self):
        service = GeospatialEvidenceService(project_root=BASE_DIR)
        dataset = get_default_registry().get("fema_nfhl_local")
        for changes in ({"status": "retired"}, {"exact_service_or_download_url": ""}):
            with (
                patch.object(service.registry, "get", return_value=dataset.model_copy(update=changes)),
                patch.object(service.local_adapter, "check_point") as adapter,
            ):
                evidence = service.check_point(dataset.dataset_id, 37.79, -122.19)
            adapter.assert_not_called()
            self.assertEqual(evidence.evidence_status, "not_checked")
            self.assertIsNone(evidence.matched)

    def test_wildfire_api_fails_closed_when_response_exceeds_payload_budget(self):
        valid_layer = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-122.3, 37.7],
                        [-122.1, 37.7],
                        [-122.1, 37.9],
                        [-122.3, 37.9],
                        [-122.3, 37.7],
                    ]],
                },
            }],
        }
        oversized = {
            **valid_layer,
            "oversized_test_value": "x" * 4_000_000,
        }
        with tempfile.TemporaryDirectory() as directory:
            slice_path = (
                Path(directory)
                / "static"
                / "processed"
                / "wildfire_by_zip"
                / "94619.geojson"
            )
            slice_path.parent.mkdir(parents=True)
            slice_path.write_text(json.dumps(valid_layer), encoding="utf-8")
            with (
                patch.dict(os.environ, {VERIFIED_ONLY_ENV: "0"}),
                patch(
                    "app.map_dataset_publication_gate",
                    return_value=(publishable_decision("calfire_fhsz_local"), None),
                ),
                patch("app.BASE_DIR", directory),
                patch("app.load_geojson_file") as raw_loader,
                patch("app.filter_geojson_by_bounds", return_value=oversized),
            ):
                response = self.client.get("/api/wildfire-zones?zip=94619")
            raw_loader.assert_not_called()
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["features"], [])
        self.assertEqual(payload["data_status"], "data_unavailable")
        self.assertIn("does not establish low hazard or safety", payload["message"])

    def test_wildfire_api_reads_only_the_processed_zip_slice(self):
        valid_layer = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"FHSZ": 3, "FHSZ_Description": "Very High"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [-122.20, 37.78],
                        [-122.18, 37.78],
                        [-122.18, 37.80],
                        [-122.20, 37.80],
                        [-122.20, 37.78],
                    ]],
                },
            }],
        }
        with tempfile.TemporaryDirectory() as directory:
            slice_path = (
                Path(directory)
                / "static"
                / "processed"
                / "wildfire_by_zip"
                / "94619.geojson"
            )
            slice_path.parent.mkdir(parents=True)
            slice_path.write_text(json.dumps(valid_layer), encoding="utf-8")
            with (
                patch.dict(os.environ, {VERIFIED_ONLY_ENV: "0"}),
                patch(
                    "app.map_dataset_publication_gate",
                    return_value=(publishable_decision("calfire_fhsz_local"), None),
                ),
                patch("app.BASE_DIR", directory),
                patch("app.load_geojson_file") as raw_loader,
            ):
                response = self.client.get("/api/wildfire-zones?zip=94619")
            raw_loader.assert_not_called()

        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["data_status"], "checked")
        self.assertEqual(payload["feature_count"], 1)
        self.assertEqual(payload["dataset_id"], "calfire_fhsz_local")
        self.assertEqual(payload["address_match_status"], "not_checked")
        self.assertIn("not address evidence", payload["message"])

    def test_fault_api_fails_closed_when_response_exceeds_payload_budget(self):
        oversized = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"oversized_test_value": "x" * 2_500_000},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-122.3, 37.7], [-122.1, 37.9]],
                },
            }],
        }
        with (
            patch.dict(os.environ, {VERIFIED_ONLY_ENV: "0"}),
            patch(
                "app.map_dataset_publication_gate",
                return_value=(
                    publishable_decision("usgs_cgs_faults_local"),
                    None,
                ),
            ),
            patch("app.load_fault_layer", return_value={"data": oversized}),
        ):
            response = self.client.get("/api/fault-lines")
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["features"], [])
        self.assertEqual(payload["data_status"], "data_unavailable")
        self.assertIn("safe response limit", payload["message"])

    def test_deployed_address_checks_report_official_geometry(self):
        with patch.dict(os.environ, {"DEPLOYMENT_ENV": "production", VERIFIED_ONLY_ENV: "1"}):
            wildfire = check_wildfire_layer(37.5944011, -121.8876726)
            fault = check_fault_layer(37.831943932582284, -122.21419130603914)
        self.assertTrue(wildfire["checked"])
        self.assertEqual(wildfire["address_hazard_band"]["level"], "High")
        self.assertTrue(fault["checked"])
        self.assertIn("Hayward", fault["nearest_layer"]["name"])
        self.assertLess(fault["nearest_layer"]["distance_km"], 0.2)

    def test_obsolete_review_setting_does_not_split_the_location_cache(self):
        checked = {
            "checked": True,
            "data_status": "not_in_layer",
            "inside": False,
            "layers": [],
        }
        with (
            patch("hazard_engine.check_flood_layer", return_value=checked),
            patch("hazard_engine.check_wildfire_layer", return_value=checked) as wildfire,
            patch(
                "hazard_engine.check_fault_layer",
                return_value={
                    "checked": True,
                    "data_status": "checked",
                    "near": False,
                    "layers": [],
                },
            ),
            patch("hazard_engine.check_cgs_layers", return_value=[]),
            patch("hazard_engine.check_dam_inundation", return_value={}),
        ):
            with patch.dict(os.environ, {VERIFIED_ONLY_ENV: "0"}):
                _collect_location_checks(37.79, -122.19, "94619")
            with patch.dict(os.environ, {VERIFIED_ONLY_ENV: "1"}):
                _collect_location_checks(37.79, -122.19, "94619")
        self.assertEqual(wildfire.call_count, 1)


if __name__ == "__main__":
    unittest.main()

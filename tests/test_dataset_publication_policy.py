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
    build_hazard_results,
    check_fault_layer,
    check_wildfire_layer,
    clear_location_check_cache,
)
from pydantic_models import LocationResult
from security_utils import reset_rate_limits


BASE_DIR = Path(__file__).resolve().parents[1]
VERIFIED_ONLY_ENV = "STAYREADY_REQUIRE_VERIFIED_DATASETS"


def unavailable_check():
    return {
        "checked": False,
        "data_status": "data_unavailable",
        "inside": None,
        "near": None,
        "layers": [],
    }


def publishable_decision(dataset_id):
    return {
        "dataset_id": dataset_id,
        "dataset_version": "test-version",
        "dataset_review_status": "provisional",
        "publication_status": "provisional_preview",
        "publishable": True,
        "verified_only_required": False,
        "source_agency": "Test agency",
        "source_url": "https://example.gov/source",
        "message": "Provisional preview.",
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

    def test_service_withholds_provisional_dataset_before_adapter_access(self):
        service = GeospatialEvidenceService(
            project_root=BASE_DIR,
            registry=get_default_registry(),
        )
        with (
            patch.dict(os.environ, {VERIFIED_ONLY_ENV: "1"}),
            patch.object(service.local_adapter, "check_point") as adapter_check,
        ):
            evidence = service.check_point(
                "calfire_fhsz_local",
                37.79,
                -122.19,
            )
        adapter_check.assert_not_called()
        self.assertEqual(evidence.evidence_status, "not_checked")
        self.assertIsNone(evidence.matched)
        self.assertEqual(evidence.public_claim_status, "not_evaluated")
        self.assertIn("named human reviewer", evidence.limitations[0])

    def test_policy_preserves_provisional_preview_when_verified_only_is_off(self):
        service = GeospatialEvidenceService(project_root=BASE_DIR)
        with patch.dict(os.environ, {VERIFIED_ONLY_ENV: "0"}):
            decision = service.publication_decision("calfire_fhsz_local")
        self.assertTrue(decision["publishable"])
        self.assertEqual(decision["publication_status"], "provisional_preview")
        self.assertEqual(decision["dataset_review_status"], "provisional")

    def test_wildfire_api_withholds_before_loading_large_geojson(self):
        with (
            patch.dict(os.environ, {VERIFIED_ONLY_ENV: "1"}),
            patch("app.load_geojson_file") as loader,
        ):
            response = self.client.get(
                "/api/wildfire-zones?zip=94619&lat=37.79&lon=-122.19"
            )
        loader.assert_not_called()
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["features"], [])
        self.assertEqual(payload["data_status"], "not_checked")
        self.assertEqual(
            payload["publication_status"],
            "withheld_pending_verification",
        )
        self.assertEqual(payload["dataset_review_status"], "provisional")
        self.assertEqual(payload["address_match_status"], "not_checked")

    def test_fault_api_withholds_before_loading_geojson(self):
        with (
            patch.dict(os.environ, {VERIFIED_ONLY_ENV: "1"}),
            patch("app.load_geojson_file") as loader,
        ):
            response = self.client.get("/api/fault-lines")
        loader.assert_not_called()
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["features"], [])
        self.assertEqual(payload["data_status"], "not_checked")
        self.assertEqual(
            payload["publication_status"],
            "withheld_pending_verification",
        )
        self.assertEqual(payload["dataset_id"], "usgs_cgs_faults_local")

    def test_deployed_preview_setting_cannot_publish_unverified_fema_overlay(self):
        with patch.dict(os.environ, {"DEPLOYMENT_ENV": "staging", VERIFIED_ONLY_ENV: "0"}):
            payload = self.client.get("/api/flood-zones?zip=94612").get_json()
            raw = self.client.get("/static/FldHaz.geojson")
            processed = self.client.get("/static/processed/flood_by_zip/94612.geojson")
        self.assertEqual(payload["features"], [])
        self.assertEqual(payload["publication_status"], "withheld_pending_verification")
        self.assertEqual(raw.status_code, 404)
        self.assertEqual(processed.status_code, 404)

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
            patch("app.load_geojson_file", return_value=oversized),
        ):
            response = self.client.get("/api/fault-lines")
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["features"], [])
        self.assertEqual(payload["data_status"], "data_unavailable")
        self.assertIn("safe response limit", payload["message"])

    def test_address_summary_cannot_publish_wildfire_or_fault_evidence(self):
        with (
            patch.dict(os.environ, {VERIFIED_ONLY_ENV: "1"}),
            patch("hazard_engine.scan_polygon_features_at_point") as wildfire_scan,
            patch("hazard_engine.load_geojson") as fault_loader,
        ):
            wildfire = check_wildfire_layer(37.79, -122.19)
            fault = check_fault_layer(37.79, -122.19)
        wildfire_scan.assert_not_called()
        fault_loader.assert_not_called()
        for check in (wildfire, fault):
            self.assertFalse(check["checked"])
            self.assertEqual(check["data_status"], "not_checked")
            self.assertEqual(
                check["publication_status"],
                "withheld_pending_verification",
            )
            self.assertEqual(
                check["geospatial_evidence"]["evidence_status"],
                "not_checked",
            )

        location = LocationResult(
            input_address="Public civic test address",
            formatted_address="Public civic test address, Oakland, California",
            lat=37.79,
            lon=-122.19,
            city="Oakland",
            county="Alameda County",
            zip_code="94619",
        )
        checks = {
            "flood": unavailable_check(),
            "wildfire": wildfire,
            "fault": fault,
            "earthquake_cgs": [],
            "tsunami_cgs": [],
            "dam_inundation": {},
        }
        hazards = [
            {"name": "Wildfire", "slug": "wildfire", "priority_score": 5},
            {"name": "Earthquake", "slug": "earthquake", "priority_score": 5},
        ]
        with patch("hazard_engine._collect_location_checks", return_value=checks):
            results = build_hazard_results(hazards, location, {})
        by_id = {result.hazard_id: result for result in results}

        for hazard_id, dataset_id in (
            ("wildfire", "calfire_fhsz_local"),
            ("earthquake", "usgs_cgs_faults_local"),
        ):
            result = by_id[hazard_id]
            self.assertEqual(result.data_status, "not_checked")
            self.assertEqual(result.hazard_exposure, "not_checked")
            self.assertIsNone(result.is_in_hazard_zone)
            self.assertEqual(result.match_type, "none")
            self.assertIn("withheld pending", result.why_shown.lower())
            records = [
                item
                for item in result.normalized_mapped_evidence
                if item["dataset_id"] == dataset_id
            ]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["status"], "not_checked")
            self.assertIsNone(records[0]["matched"])

    def test_location_cache_separates_publication_policy_modes(self):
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
        self.assertEqual(wildfire.call_count, 2)


if __name__ == "__main__":
    unittest.main()

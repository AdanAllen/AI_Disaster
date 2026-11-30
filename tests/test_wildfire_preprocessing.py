import json
import tempfile
import unittest
from pathlib import Path

from scripts.preprocess_calfire_wildfire import build_slices, sha256_file


BASE_DIR = Path(__file__).resolve().parents[1]


def write_feature_collection(path, features):
    path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}),
        encoding="utf-8",
    )


class WildfirePreprocessingTests(unittest.TestCase):
    def test_build_is_deterministic_pruned_and_display_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wildfire_path = root / "wildfire.geojson"
            zip_path = root / "zips.geojson"
            output_path = root / "processed"
            polygon = {
                "type": "Polygon",
                "coordinates": [[
                    [-122.30, 37.70],
                    [-122.10, 37.70],
                    [-122.10, 37.90],
                    [-122.30, 37.90],
                    [-122.30, 37.70],
                ]],
            }
            write_feature_collection(wildfire_path, [{
                "type": "Feature",
                "properties": {
                    "OBJECTID": 7,
                    "FHSZ": 3,
                    "FHSZ_Description": "Very High",
                    "UNNEEDED_FIELD": "must not ship",
                },
                "geometry": polygon,
            }])
            write_feature_collection(zip_path, [{
                "type": "Feature",
                "properties": {"ZIP_CODE": "94619"},
                "geometry": polygon,
            }])

            first_manifest = build_slices(
                wildfire_path,
                zip_path,
                output_path,
                tolerance=0.00012,
            )
            first_slice = (output_path / "94619.geojson").read_bytes()
            second_manifest = build_slices(
                wildfire_path,
                zip_path,
                output_path,
                tolerance=0.00012,
            )
            second_slice = (output_path / "94619.geojson").read_bytes()

            self.assertEqual(first_manifest, second_manifest)
            self.assertEqual(first_slice, second_slice)
            payload = json.loads(first_slice)
            properties = payload["features"][0]["properties"]
            self.assertEqual(properties["FHSZ_Description"], "Very High")
            self.assertNotIn("UNNEEDED_FIELD", properties)
            self.assertEqual(payload["processing"]["purpose"], "display_only")
            self.assertFalse(payload["processing"]["address_evidence_source"])

    def test_committed_slices_match_sources_and_stay_within_endpoint_budget(self):
        output_path = BASE_DIR / "static" / "processed" / "wildfire_by_zip"
        manifest = json.loads((output_path / "manifest.json").read_text())

        self.assertEqual(
            manifest["source_sha256"],
            sha256_file(BASE_DIR / "static" / "FireHaz.geojson"),
        )
        self.assertEqual(
            manifest["zip_boundaries_sha256"],
            sha256_file(BASE_DIR / "static" / "zipbound.geojson"),
        )
        self.assertFalse(manifest["processing"]["address_evidence_source"])
        self.assertGreater(manifest["zip_count"], 0)
        for zip_code, metadata in manifest["files"].items():
            slice_path = output_path / f"{zip_code}.geojson"
            self.assertTrue(slice_path.is_file())
            self.assertEqual(slice_path.stat().st_size, metadata["bytes"])
            self.assertLessEqual(metadata["bytes"], 1_000_000)


if __name__ == "__main__":
    unittest.main()

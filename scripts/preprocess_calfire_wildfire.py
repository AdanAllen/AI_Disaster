#!/usr/bin/env python3
"""Build small, display-only CAL FIRE GeoJSON files by Alameda County ZIP.

These simplified slices are for the interactive map only. Address evidence must
continue to use the registered raw/indexed datasets and publication policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from shapely.geometry import mapping, shape
from shapely.strtree import STRtree


KEPT_PROPERTIES = (
    "OBJECTID",
    "FHSZ",
    "FHSZ_Description",
    "SRA",
    "AUTHORITY",
    "ADOPTION_STATUS",
)


def read_feature_collection(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if payload.get("type") != "FeatureCollection":
        raise ValueError(f"{path} is not a GeoJSON FeatureCollection")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_slices(
    input_path: Path,
    zip_boundary_path: Path,
    output_dir: Path,
    tolerance: float,
) -> dict:
    wildfire = read_feature_collection(input_path)
    zip_boundaries = read_feature_collection(zip_boundary_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    zip_records = []
    for feature in zip_boundaries.get("features", []):
        zip_code = str((feature.get("properties") or {}).get("ZIP_CODE") or "")
        if not zip_code.isdigit() or len(zip_code) != 5:
            continue
        try:
            geometry = shape(feature.get("geometry"))
        except Exception:
            continue
        if not geometry.is_empty and geometry.is_valid:
            zip_records.append((zip_code, geometry))

    tree = STRtree([record[1] for record in zip_records])
    features_by_zip = {zip_code: [] for zip_code, _geometry in zip_records}
    skipped = 0

    for feature in wildfire.get("features", []):
        try:
            geometry = shape(feature.get("geometry"))
        except Exception:
            skipped += 1
            continue
        if geometry.is_empty or not geometry.is_valid:
            skipped += 1
            continue

        properties = feature.get("properties") or {}
        kept = {
            key: properties.get(key)
            for key in KEPT_PROPERTIES
            if key in properties
        }

        for index in sorted(int(value) for value in tree.query(geometry, predicate="intersects")):
            zip_code, zip_geometry = zip_records[index]
            clipped = geometry.intersection(zip_geometry)
            if clipped.is_empty:
                continue
            simplified = clipped.simplify(tolerance, preserve_topology=True)
            if simplified.is_empty or not simplified.is_valid:
                simplified = clipped
            features_by_zip[zip_code].append({
                "type": "Feature",
                "properties": kept,
                "geometry": mapping(simplified),
            })

    manifest_files = {}
    expected_files = set()
    for zip_code, features in sorted(features_by_zip.items()):
        if not features:
            continue
        destination = output_dir / f"{zip_code}.geojson"
        expected_files.add(destination.name)
        destination.write_text(
            json.dumps({
                "type": "FeatureCollection",
                "features": features,
                "source": "CAL FIRE hazard severity zones",
                "processing": {
                    "purpose": "display_only",
                    "simplified": True,
                    "clipped_to_zip": zip_code,
                    "tolerance_degrees": tolerance,
                    "address_evidence_source": False,
                },
            }, separators=(",", ":")),
            encoding="utf-8",
        )
        manifest_files[zip_code] = {
            "feature_count": len(features),
            "bytes": destination.stat().st_size,
        }

    # Remove only stale generated ZIP slices inside this dedicated directory.
    for existing in output_dir.glob("*.geojson"):
        if existing.name not in expected_files:
            existing.unlink()

    manifest = {
        "source": str(input_path),
        "source_sha256": sha256_file(input_path),
        "zip_boundaries": str(zip_boundary_path),
        "zip_boundaries_sha256": sha256_file(zip_boundary_path),
        "zip_count": len(manifest_files),
        "skipped_invalid_features": skipped,
        "processing": {
            "purpose": "display_only",
            "tolerance_degrees": tolerance,
            "address_evidence_source": False,
        },
        "files": manifest_files,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="static/FireHaz.geojson")
    parser.add_argument("--zip-boundaries", default="static/zipbound.geojson")
    parser.add_argument("--output", default="static/processed/wildfire_by_zip")
    parser.add_argument("--tolerance", type=float, default=0.00012)
    args = parser.parse_args()

    manifest = build_slices(
        Path(args.input),
        Path(args.zip_boundaries),
        Path(args.output),
        args.tolerance,
    )
    print(
        f"Wrote {manifest['zip_count']} wildfire ZIP files; "
        f"skipped {manifest['skipped_invalid_features']} invalid features."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


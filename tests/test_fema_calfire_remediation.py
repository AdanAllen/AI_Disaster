import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

from geospatial.address_ratings import calfire_sra_band, fema_flood_band
from geospatial.registry import get_default_registry
from hazard_engine import (
    OAKLAND_WILDFIRE_DATASET,
    check_flood_layer,
    check_oakland_wildfire_layer,
    check_wildfire_layer,
)


ROOT = Path(__file__).resolve().parents[1]


def test_fema_regression_controls_match_current_official_categories():
    sunol = check_flood_layer(37.5944011, -121.8876726)
    boundary = check_flood_layer(37.58550595, -122.1412945052)
    zone_d = check_flood_layer(37.5519146164, -122.0868773141)

    assert sunol["evaluation_status"] == "not_matched"
    assert {item["zone"] for item in sunol["layers"]} == {"X"}
    assert boundary["evaluation_status"] == "matched"
    assert {item["zone"] for item in boundary["layers"]} == {"AE"}
    assert zone_d["evaluation_status"] == "not_evaluated"
    assert {item["zone"] for item in zone_d["layers"]} == {"D"}


def test_calfire_selects_effective_sra_after_responsibility_check():
    result = check_wildfire_layer(37.5944011, -121.8876726)

    assert result["responsibility_area"] == "SRA"
    assert result["applicability_status"] == "effective_sra"
    assert result["evaluation_status"] == "matched"
    assert {item["hazard_class"] for item in result["layers"]} == {"High"}
    assert all(item["authority"] == "effective_sra" for item in result["layers"])


def test_calfire_lra_recommendation_is_not_an_adopted_match():
    result = check_wildfire_layer(37.7664278, -122.2436494)

    assert result["responsibility_area"] == "LRA"
    assert result["applicability_status"] == "lra_recommendation_only"
    assert result["inside"] is False
    assert result["layers"] == []


def test_calfire_fra_is_not_misreported_as_a_non_match():
    result = check_wildfire_layer(37.6803311499, -121.7075976692)

    assert result["responsibility_area"] == "FRA"
    assert result["evaluation_status"] == "not_evaluated"
    assert result["checked"] is False
    assert result["inside"] is False


def test_lra_adoption_matrix_is_complete_and_fail_closed():
    matrix = json.loads(
        (ROOT / "data/geospatial/calfire_lra_adoption_matrix.json").read_text()
    )

    assert len(matrix["jurisdictions"]) == 15
    documented = [item for item in matrix["jurisdictions"] if item["adoption_status"] == "adopted_geometry_unverified"]
    assert {item["jurisdiction_id"] for item in documented} == {
        "oakland", "berkeley", "fremont", "unincorporated_alameda_county",
    }
    assert all(item["adoption_evidence_url"] and item["local_map_url"] for item in documented)
    assert not any(item["adoption_status"] == "verified" for item in matrix["jurisdictions"])


def test_high_medium_low_flood_bands_require_explicit_consistent_categories():
    panel = {"FIRM_PAN": "06001C0067H", "EFF_DATE": "2018-12-21"}
    high = {"zone": "AE", "sfha": "T"}
    medium = {"zone": "X", "zone_subtype": "0.2 PCT ANNUAL CHANCE FLOOD HAZARD", "sfha": "F"}
    low = {"zone": "X", "zone_subtype": "AREA OF MINIMAL FLOOD HAZARD", "sfha": "F"}
    for evidence, expected in ((high, "High"), (medium, "Medium"), (low, "Low")):
        band = fema_flood_band([evidence], panel)
        assert band["level"] == expected
        assert "06001C0067H" in band["reference"]
    for features in ([], [low, medium], [{"zone": "D"}], [{"zone": "X", "sfha": "F"}],
                     [{**low, "zone_subtype": "AREA WITH REDUCED FLOOD RISK DUE TO LEVEE"}]):
        assert fema_flood_band(features, panel) is None
    assert fema_flood_band([low], {}) is None


def test_calfire_bands_keep_the_state_severity_and_skip_ambiguous_boundaries():
    for source_class, display in (("Moderate", "Medium"), ("High", "High"), ("Very High", "High")):
        band = calfire_sra_band([{"hazard_class": source_class}], "Effective State Responsibility Area map")
        assert band["level"] == display and band["category"].endswith(source_class)
    assert calfire_sra_band([], "edition") is None
    assert calfire_sra_band([{"hazard_class": "High"}, {"hazard_class": "Moderate"}], "edition") is None


def test_address_bands_require_reviewed_editions_on_the_normal_check_path(monkeypatch):
    dataset_ids = {"fema_nfhl_local", "calfire_fhsz_local"}
    registry = get_default_registry()
    originals = {key: registry.get(key) for key in dataset_ids}
    city_hall = (37.80539682125327, -122.27278362400182)
    sunol_school = (37.5944011, -121.8876726)
    assert check_flood_layer(*city_hall).get("address_hazard_band") is None
    assert check_wildfire_layer(*sunol_school).get("address_hazard_band") is None
    fixtures = {key: value.model_copy(update={"status": "verified", "human_reviewer": "Unit test fixture", "human_reviewed_at": date(2026, 12, 5)}) for key, value in originals.items()}
    lookup = registry.get
    monkeypatch.setenv("STAYREADY_REQUIRE_VERIFIED_DATASETS", "1")
    with patch.object(registry, "get", side_effect=lambda key: fixtures.get(key) or lookup(key)):
        assert check_flood_layer(*city_hall)["address_hazard_band"]["level"] == "Low"
        assert check_wildfire_layer(*sunol_school)["address_hazard_band"]["level"] == "High"
        assert check_wildfire_layer(*city_hall).get("address_hazard_band") is None


def test_oakland_adopted_designation_obeys_the_publication_gate(monkeypatch):
    point = (37.831943932582284, -122.21419130603914)
    registry = get_default_registry()
    dataset = registry.get(OAKLAND_WILDFIRE_DATASET)
    with (
        patch("geospatial.adapters.arcgis_feature_service._remote_record_count", return_value=1),
        patch("geospatial.adapters.arcgis_feature_service.requests.get") as query,
    ):
        query.return_value.json.return_value = {"features": [{"attributes": {"HAZ_CLASS": "Very High"}}]}
        monkeypatch.setenv("STAYREADY_REQUIRE_VERIFIED_DATASETS", "1")
        withheld = check_oakland_wildfire_layer(*point)
        assert withheld["data_status"] == "not_checked"
        assert withheld["layers"] == []
        query.assert_not_called()

        monkeypatch.delenv("STAYREADY_REQUIRE_VERIFIED_DATASETS")
        preview = check_oakland_wildfire_layer(*point)
        assert preview["inside"] is True
        assert preview["address_hazard_band"] is None

        approved = dataset.model_copy(update={
            "status": "verified",
            "human_reviewer": "Unit test fixture",
            "human_reviewed_at": date(2026, 12, 5),
        })
        monkeypatch.setenv("STAYREADY_REQUIRE_VERIFIED_DATASETS", "1")
        with patch.object(registry, "get", return_value=approved):
            verified = check_oakland_wildfire_layer(*point)
            assert verified["address_hazard_band"]["level"] == "High"
            assert verified["address_hazard_band"]["category"].endswith("Very High")
            query.return_value.json.return_value = {"features": []}
            outside = check_oakland_wildfire_layer(*point)
            assert outside["checked"] is True
            assert outside["inside"] is False
            assert outside["address_hazard_band"] is None

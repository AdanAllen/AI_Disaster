import re
import unittest
from pathlib import Path
from unittest.mock import patch

import hazard_priority
from geospatial.service import WITHHELD_MESSAGE
from risk_summary_view_model import build_canonical_risk_summary


BASE_DIR = Path(__file__).resolve().parents[1]


def location(city="Berkeley"):
    return {
        "location_mode": "address",
        "has_precise_location": True,
        "display_name": f"{city} City Hall",
        "city": city,
        "county": "Alameda County",
    }


def evidence(*, matched, dataset, label, claim_type="regulatory_zone"):
    return {
        "matched": matched,
        "dataset_id": dataset.lower().replace(" ", "_"),
        "dataset_name": dataset,
        "result_label": label,
        "status_label": "Mapped match found" if matched else "No mapped match found",
        "claim_type": claim_type,
        "source_agency": "Official test agency",
        "source_url": "https://example.gov/dataset",
        "public_claim_status": "official_provisional",
    }


def hazard(slug="earthquake", *, exposure="no_mapped_match", data_status="not_in_layer", records=None, why="Preparedness remains important."):
    return {
        "slug": slug,
        "name": slug.replace("-", " ").title(),
        "scope": "address_level",
        "hazard_exposure": exposure,
        "data_status": data_status,
        "normalized_mapped_evidence": records or [],
        "additional_geospatial_evidence": records or [],
        "priority_reasons": [why],
        "why_shown": why,
        "review_status": "draft_reviewed",
        "limitations": ["Not a property-damage prediction."],
        "sources": [{"name": "Official test source", "url": "https://example.gov/source"}],
        "recommended_actions": [{
            "instruction": "Practice the official protective action.",
            "time_buckets": ["before"],
        }],
    }


def oakland_priority(*, publishable=False):
    return {
        "slug": "earthquake",
        "probability": "High",
        "impact": "Medium",
        "official_lhmp_priority": "High",
        "claim_record_publishable": publishable,
        "document_status": "draft",
        "source_document": "Draft Oakland 2026-2031 Local Hazard Mitigation Plan",
        "source_page": 316,
        "source_table": "Table 17-1",
        "sources_used": [{
            "name": "Draft Oakland 2026-2031 Local Hazard Mitigation Plan",
            "url": "https://www.oaklandca.gov/topics/local-hazard-mitigation-plan",
            "reference": "Table 17-1; page 316",
            "document_status": "draft",
        }],
        "limitations": ["Draft source."],
        "sub_area_context": {
            "sub_area": "Downtown",
            "sub_area_status": "Matched official Oakland plan-area polygon",
            "sub_area_match_status": "Matched official Oakland plan-area polygon",
            "boundary_warning": "",
        },
    }


class CanonicalRiskSummaryTests(unittest.TestCase):
    def test_published_context_uses_building_city_and_region_at_their_own_scope(self):
        city_hall = {**location("Oakland"), "address": "1 Frank H. Ogawa Plaza, Oakland, CA, 94612"}
        nearby = {**city_hall, "address": "11 Frank H Ogawa Plz, Oakland, CA, 94612"}
        for context, expected_scopes in (
            (city_hall, ["Oakland City Hall", "San Francisco Bay region", "Oakland", "Oakland"]),
            (nearby, ["San Francisco Bay region", "Oakland", "Oakland"]),
            ({**city_hall, "location_mode": "map_pin"}, ["San Francisco Bay region", "Oakland", "Oakland"]),
            (location("Berkeley"), ["San Francisco Bay region"]),
            ({"county": "Alameda County", "location_mode": "zip"}, ["San Francisco Bay region"]),
            ({**city_hall, "county": "Contra Costa County"}, []),
        ):
            with self.subTest(context=context):
                model = build_canonical_risk_summary(context, [], [])
                facts = model["published_hazard_context"]
                self.assertEqual([fact["scope"].split(" · ")[0] for fact in facts], expected_scopes)
                self.assertTrue(all(fact["url"].startswith("https://") and fact["limit"] for fact in facts))

    def test_address_report_selects_the_city_fire_map_without_putting_the_address_in_links(self):
        address = {**location("Oakland"), "address": "1 Frank H Ogawa Plz, Oakland, CA 94612"}
        source = build_canonical_risk_summary(address, [hazard("wildfire")], [])
        guide = source["hazards"][0]["address_map_guide"]
        self.assertEqual(guide["label"], "Oakland wildfire map")
        self.assertIn("oakgis.maps.arcgis.com", guide["url"])
        self.assertNotIn("Ogawa", str(guide))
        self.assertIn("2026–2031", source["local_plan_source"]["name"])
        zip_report = build_canonical_risk_summary({**address, "location_mode": "zip"}, [hazard("wildfire")], [])
        self.assertEqual(zip_report["hazards"][0]["address_map_guide"], {})

    def test_berkeley_nonmatch_has_unknown_vulnerability_and_no_address_rating(self):
        record = evidence(matched=False, dataset="CGS Liquefaction Zones", label="No mapped match found.")
        model = build_canonical_risk_summary(location(), [hazard(records=[record])], [])
        item = model["hazards"][0]
        self.assertEqual(item["address_evidence"]["outcome"], "checked_no_match")
        self.assertEqual(item["regional_context"]["status"], "unavailable")
        self.assertEqual(item["vulnerability"]["status"], "unknown")
        self.assertNotRegex(str(item["address_evidence"]), re.compile(r"address.{0,12}(High|Medium|Low)", re.I))

    def test_oakland_draft_citywide_rating_is_withheld_without_external_review(self):
        record = evidence(matched=False, dataset="CGS Liquefaction Zones", label="No mapped match found.")
        model = build_canonical_risk_summary(location("Oakland"), [hazard(records=[record])], [oakland_priority()])
        item = model["hazards"][0]
        self.assertEqual(item["regional_context"]["priority_label"], "")
        self.assertEqual(item["regional_context"]["status"], "unavailable")
        self.assertEqual(item["regional_context"]["source_status"], "draft")
        self.assertIn("No eligible", item["regional_context"]["explanation"])
        self.assertEqual(item["address_evidence"]["outcome"], "checked_no_match")
        self.assertNotIn("High", item["address_evidence"]["label"])

    def test_externally_reviewed_citywide_context_can_be_displayed(self):
        record = evidence(
            matched=False,
            dataset="CGS Liquefaction Zones",
            label="No mapped match found.",
        )
        item = build_canonical_risk_summary(
            location("Oakland"),
            [hazard(records=[record])],
            [oakland_priority(publishable=True)],
        )["hazards"][0]

        self.assertEqual(item["regional_context"]["status"], "available")
        self.assertEqual(item["regional_context"]["priority_label"], "High")
        self.assertIn("citywide", item["regional_context"]["explanation"])

    def test_oakland_subarea_context_is_withheld_without_external_review(self):
        record = evidence(matched=False, dataset="CGS Liquefaction Zones", label="No mapped match found.")
        item = build_canonical_risk_summary(location("Oakland"), [hazard(records=[record])], [oakland_priority()])["hazards"][0]
        self.assertEqual(item["subarea_context"]["status"], "unavailable")
        self.assertEqual(item["subarea_context"]["subarea_name"], "Downtown")
        self.assertEqual(item["subarea_context"]["source_status"], "")
        self.assertEqual(item["subarea_context"]["findings"], [])
        self.assertEqual(item["subarea_context"]["claims"], [])
        self.assertEqual(item["regional_context"]["priority_label"], "")
        self.assertEqual(item["address_evidence"]["outcome"], "checked_no_match")
        self.assertNotRegex(str(item["subarea_context"]), re.compile(r"property.{0,12}(High|Medium|Low)", re.I))

    def test_positive_address_finding_outranks_subarea_attention(self):
        record = evidence(matched=True, dataset="CGS Liquefaction Zones", label="Inside a CGS mapped liquefaction zone.")
        item = build_canonical_risk_summary(
            location("Oakland"),
            [hazard(exposure="mapped_match", data_status="checked", records=[record])],
            [oakland_priority()],
        )["hazards"][0]
        self.assertEqual(item["attention"]["label"], "Direct mapped concern")
        self.assertEqual(item["subarea_context"]["status"], "unavailable")

    def test_unreviewed_subarea_value_is_withheld(self):
        source = hazard_priority.load_priority_data()
        fake = {**source, "sub_area_evidence": {
            "review_gate": {"production_statuses": ["reviewed"], "required_fields": ["reviewer"]},
            "records": [{
                "jurisdiction": "Oakland", "subarea_name": "Downtown", "hazard_id": "earthquake",
                "review_status": "candidate", "reviewer": "", "permitted_use": "subarea_context_only",
                "display_text": "Invented candidate value.",
            }],
        }}
        hazard_priority._community_context_for_hazard.__globals__["load_priority_data"].cache_clear()
        with patch("hazard_priority.load_priority_data", return_value=fake):
            result = hazard_priority.reviewed_subarea_context_for_hazard("Oakland", "Downtown", "earthquake")
        self.assertEqual(result["status"], "Unavailable")
        self.assertNotIn("Invented", str(result))

    def test_positive_flood_preserves_official_category_without_overall_score(self):
        record = evidence(matched=True, dataset="FEMA NFHL", label="Special Flood Hazard Area, Zone AE")
        item = build_canonical_risk_summary(location(), [hazard("flood", exposure="mapped_match", data_status="checked", records=[record])], [])["hazards"][0]
        self.assertEqual(item["address_evidence"]["outcome"], "mapped_match")
        self.assertIn("Zone AE", item["address_evidence"]["findings"][0])
        self.assertEqual(item["address_evidence"]["claims"][0]["dataset_or_document"], "FEMA NFHL")
        self.assertEqual(item["attention"]["label"], "Direct mapped concern")
        self.assertNotIn("risk", item["address_evidence"]["label"].lower())
        self.assertEqual(len(item["address_evidence"]["findings"]), 1)

    def test_positive_wildfire_preserves_severity_as_mapped_category(self):
        record = evidence(matched=True, dataset="CAL FIRE FHSZ", label="Very High Fire Hazard Severity Zone")
        item = build_canonical_risk_summary(location(), [hazard("wildfire", exposure="mapped_match", data_status="checked", records=[record])], [])["hazards"][0]
        self.assertIn("Very High Fire Hazard Severity Zone", item["address_evidence"]["findings"])
        self.assertIn("fire-hazard-severity", item["address_evidence"]["explanation"])
        self.assertIn("does not estimate personal annual wildfire probability", item["address_evidence"]["explanation"].lower())

    def test_production_normalized_shape_preserves_exact_official_category(self):
        record = {
            "dataset_id": "fema_nfhl_local",
            "label": "National Flood Hazard Layer ZIP-filtered local snapshot",
            "matched": True,
            "claim_type": "regulatory_zone",
            "source_agency": "Federal Emergency Management Agency",
            "source_url": "https://www.fema.gov/flood-maps/national-flood-hazard-layer",
            "details": {
                "matched_layers": [{"name": "Special Flood Hazard Area, Zone AE"}],
                "public_claim_status": "official_provisional",
            },
        }
        item = build_canonical_risk_summary(
            location(),
            [hazard("flood", exposure="mapped_match", data_status="checked", records=[record])],
            [],
        )["hazards"][0]
        self.assertEqual(item["address_evidence"]["findings"], ["This address is in Special Flood Hazard Area, Zone AE."])
        self.assertEqual(item["address_evidence"]["records"][0]["review_status"], "official_provisional")

    def test_valid_match_and_failed_source_remain_visible_together(self):
        matched = evidence(matched=True, dataset="FEMA NFHL", label="Special Flood Hazard Area, Zone AE")
        unavailable = {
            "dataset_id": "secondary_flood_source",
            "dataset_name": "Secondary official flood source",
            "checked": False,
            "data_available": False,
            "claim_type": "regulatory_zone",
            "source_agency": "Official test agency",
        }
        item = build_canonical_risk_summary(
            location(),
            [hazard("flood", exposure="mapped_match", data_status="checked", records=[matched, unavailable])],
            [],
        )["hazards"][0]
        self.assertEqual(item["address_evidence"]["outcome"], "mapped_match")
        self.assertTrue(item["address_evidence"]["has_source_failures"])
        self.assertEqual(
            {record["status"] for record in item["address_evidence"]["records"]},
            {"mapped_match", "data_unavailable"},
        )

    def test_result_quality_counts_completed_and_unavailable_sources(self):
        matched = evidence(matched=True, dataset="FEMA NFHL", label="Special Flood Hazard Area, Zone AE")
        unavailable = {
            "dataset_id": "secondary_flood_source",
            "dataset_name": "Secondary official flood source",
            "checked": False,
            "data_available": False,
        }
        model = build_canonical_risk_summary(
            location(),
            [hazard("flood", exposure="mapped_match", data_status="checked", records=[matched, unavailable])],
            [],
        )
        self.assertEqual(model["result_quality"]["completed_check_count"], 1)
        self.assertEqual(model["result_quality"]["unavailable_check_count"], 1)
        self.assertIn("unavailable", model["result_quality"]["status_label"])

    def test_fault_proximity_preserves_distance_without_zone_membership(self):
        record = evidence(matched=True, dataset="USGS fault traces", label="Hayward Fault — 0.4 km away", claim_type="proximity")
        item = build_canonical_risk_summary(location(), [hazard(exposure="proximity_context", data_status="checked", records=[record])], [])["hazards"][0]
        self.assertEqual(item["address_evidence"]["outcome"], "proximity_context")
        self.assertIn("0.4 km", item["address_evidence"]["findings"][0])
        self.assertIn("not polygon", item["address_evidence"]["explanation"])
        self.assertNotIn("High", item["address_evidence"]["label"])
        self.assertEqual(item["address_evidence"]["claims"][0]["dataset_or_document"], "USGS fault traces")
        self.assertEqual(item["address_evidence"]["claims"][0]["url"], "https://example.gov/dataset")

    def test_both_fault_distance_and_zone_membership_are_primary_findings(self):
        zone = evidence(matched=True, dataset="CGS fault rupture zones", label="Inside a mapped fault rupture zone.")
        distance = evidence(
            matched=None, dataset="USGS fault traces", label="The Hayward fault is about 130 feet away.",
            claim_type="proximity",
        )
        distance.update({"near": True, "exposure": "proximity_context"})
        model = build_canonical_risk_summary(
            location("Oakland"), [hazard(exposure="mapped_match", data_status="checked", records=[distance, zone])], [],
        )
        address_evidence = model["hazards"][0]["address_evidence"]
        self.assertEqual(address_evidence["outcome"], "mapped_match")
        self.assertEqual(address_evidence["findings"], [zone["result_label"], distance["result_label"]])

    def test_unavailable_does_not_become_low_or_use_zip(self):
        unavailable = hazard(exposure="not_checked", data_status="data_unavailable")
        unavailable["legacy_score"] = 1
        item = build_canonical_risk_summary(location(), [unavailable], [])["hazards"][0]
        self.assertEqual(item["address_evidence"]["outcome"], "data_unavailable")
        self.assertNotRegex(str(item["address_evidence"]), re.compile(r"\bLow\b"))
        self.assertNotIn("ZIP", str(item["address_evidence"]))

    def test_false_match_with_intersection_words_fails_closed(self):
        contradictory = evidence(matched=False, dataset="CGS Liquefaction Zones", label="Inside mapped liquefaction zone")
        item = build_canonical_risk_summary(location(), [hazard(records=[contradictory])], [])["hazards"][0]
        self.assertEqual(item["address_evidence"]["outcome"], "checked_no_match")
        self.assertEqual(item["address_evidence"]["findings"], ["No mapped match found in CGS Liquefaction Zones."])
        self.assertEqual(item["address_evidence"]["claims"][0]["review_status"], "official_provisional")

    def test_template_and_css_define_adaptive_evidence_cards(self):
        template = (BASE_DIR / "templates" / "_risk_summary_reference.html").read_text(encoding="utf-8")
        css = (BASE_DIR / "static" / "css" / "product.css").read_text(encoding="utf-8")
        for label in (
            "Hazard findings",
            "Sources and map checks",
            "Local planning context",
            "What this means",
            "What StayReady cannot determine",
        ):
            self.assertIn(label, template)
        self.assertIn("hazard.subarea_context", template)
        self.assertIn("hazard.detail_url", template)
        self.assertIn(".sr-hazard-evidence-list", css)
        self.assertIn(".sr-hazard-evidence-grid", css)
        self.assertIn("grid-template-columns: 1fr;", css)

    def test_unpublished_and_outside_coverage_have_distinct_display_states(self):
        for status, limitations, display in (
            ("not_checked", [WITHHELD_MESSAGE], "withheld"),
            ("not_covered", ["The location is outside the dataset boundary."], "outside_coverage"),
        ):
            with self.subTest(status=status):
                record = evidence(matched=None, dataset="Official flood map", label="")
                record.update({
                    "dataset_id": "fema_nfhl_local",
                    "evidence_status": status,
                    "status": "not_checked",
                    "limitations": limitations,
                })
                model = build_canonical_risk_summary(
                    location(),
                    [hazard("flood", exposure="not_checked", data_status="not_checked", records=[record])],
                    [],
                )
                address = model["hazards"][0]["address_evidence"]
                self.assertEqual(address["display_outcome"], display)
                self.assertEqual(address["records"][0]["display_state"], display)
                self.assertFalse(address["mapped_matches"])
                self.assertFalse(address["nonmatches"])
                self.assertEqual(model["result_quality"]["all_map_sources_withheld"], display == "withheld")
                expected_viewer = "https://msc.fema.gov/portal/home" if display == "withheld" else ""
                self.assertEqual(address["records"][0]["viewer_url"], expected_viewer)


if __name__ == "__main__":
    unittest.main()

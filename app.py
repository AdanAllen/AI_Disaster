from flask import Flask, abort, flash, g, render_template, request, redirect, url_for, session, jsonify
import csv
import json
import os
import posixpath
import requests
from dotenv import load_dotenv
from shapely.geometry import Point, mapping, shape
from jinja2 import TemplateNotFound
import logging
from flask import send_from_directory
from flask_wtf.csrf import CSRFError, CSRFProtect
from redis.exceptions import RedisError
from werkzeug.exceptions import HTTPException
import re
import secrets
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

from action_library_service import select_action_ids
from county_location_service import (
    OAKLAND_CITY_HALL_ADDRESS as EXAMPLE_ADDRESS,
    LocationCandidate,
    LocationServiceError,
    UnsupportedLocationInput,
    nearest_address_candidate,
    resolve_candidate,
    resolve_jurisdiction,
    suggest_locations,
)
from dam_inundation import DATASET_ID as DAM_INUNDATION_DATASET_ID
from dam_inundation import SOURCE_AGENCY as DAM_INUNDATION_SOURCE_AGENCY
from feedback_forms import (
    FEEDBACK_CATEGORIES,
    SAFE_PAGE_CONTEXTS,
    FeedbackForm,
    OrganizationInterestForm,
    UpdateInterestForm,
)
from geospatial.registry import DatasetRegistryError, get_default_registry
from geospatial.service import GeospatialEvidenceService, verified_datasets_required
from hazard_guide import build_hazard_detail_guide, build_hazard_library
from hazard_engine import build_hazard_results, merge_structured_result
from location_service import location_from_session
from rag_service import retrieve_chunks
from resident_guidance_engine import build_resident_plan
from source_registry import (
    load_hazard_registry,
    load_jurisdictions,
    load_local_plans,
    load_resident_guidance_chunks,
    source_page_payload,
    source_records_payload,
)
from submission_repository import (
    get_submission_config_status,
    save_email_interest,
    save_feedback_submission,
)
from state_store import (
    create_ephemeral_store,
    shared_state_is_required,
    store_backend_name,
    store_is_ready,
)
from supabase_repository import supabase_health as get_supabase_health
from security_utils import (
    ALLOWED_CGS_LAYER_KEYS,
    ALLOWED_HAZARD_SLUGS,
    form_rate_limit,
    rate_limit,
    safe_next_url,
    valid_address,
    valid_coordinate_pair,
    valid_short_query,
    valid_zip,
)

# --- Load env vars and setup ---
load_dotenv(".env")
load_dotenv("secret.env")
app = Flask(__name__)
DEPLOYMENT_ENV = (
    os.getenv("DEPLOYMENT_ENV")
    or os.getenv("FLASK_ENV")
    or ("production" if os.getenv("RENDER") else "development")
).strip().lower()
IS_STAGING = DEPLOYMENT_ENV == "staging"
IS_PRODUCTION = DEPLOYMENT_ENV == "production" or (
    bool(os.getenv("RENDER")) and not IS_STAGING
)
IS_DEPLOYED = IS_PRODUCTION or IS_STAGING or bool(os.getenv("RENDER"))
PUBLIC_INDEXING_ENABLED = not IS_STAGING
configured_secret = (os.getenv("FLASK_SECRET_KEY") or "").strip()
if IS_DEPLOYED and len(configured_secret) < 32:
    raise RuntimeError(
        "FLASK_SECRET_KEY must be configured with at least 32 characters in production and staging."
    )
app.secret_key = configured_secret or secrets.token_hex(32)
app.config.update(
    MAX_CONTENT_LENGTH=32 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=IS_DEPLOYED,
    SESSION_COOKIE_NAME="stayready_session",
    WTF_CSRF_TIME_LIMIT=3600,
    WTF_CSRF_CHECK_DEFAULT=False,
)
csrf = CSRFProtect(app)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_LAT = 37.75
DEFAULT_LON = -122.2
COVERAGE_BOUNDS = {
    "min_lat": 37.45,
    "max_lat": 37.91,
    "min_lon": -122.38,
    "max_lon": -121.46,
}
RISK_DATA_WARNING = "Risk data is temporarily unavailable, but general preparedness guidance is still shown."
ZIP_FALLBACK_LIMITATION = (
    "Legacy ZIP values are used only to order fallback context. They do not determine "
    "address exposure or safety."
)
FEEDBACK_ADMIN_TAGS = {
    "general_feedback": "resident_feedback",
    "confusing_language": "resident_feedback",
    "incorrect_source": "bug_source_report",
    "organization_demo": "organization_lead",
    "partnership_sponsorship": "partnership",
    "other_question": "advisor_lead",
}
UPDATE_CONSENT_VERSION = "2026-06-11"
MAX_WILDFIRE_MAP_RESPONSE_BYTES = 4_000_000
MAX_WILDFIRE_SLICE_BYTES = 1_000_000
MAX_FAULT_MAP_RESPONSE_BYTES = 2_500_000
MAP_DATA_FILES = frozenset(name.casefold() for name in (
    "FldHaz.geojson", "FemaFirmPanels.geojson", "FireHaz.geojson",
    "FireHazSRA.geojson", "FireHazLRARecommended.geojson",
    "FireResponsibilityAreas.geojson", "Fault_lines.Geojson",
))
REQUIRED_LOCAL_ARTIFACTS = (
    "static/zipbound.geojson",
    "static/countbound.geojson",
    "static/zip_risk_scores.csv",
    "static/FemaFirmPanels.geojson",
    "static/FireResponsibilityAreas.geojson",
    "static/FireHazSRA.geojson",
    "static/FireHazLRARecommended.geojson",
    "static/processed/flood_by_zip/manifest.json",
    "static/processed/wildfire_by_zip/manifest.json",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@app.after_request
def apply_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "geolocation=(self), camera=(), microphone=()"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["Content-Security-Policy-Report-Only"] = (
        "default-src 'self'; base-uri 'self'; object-src 'none'; frame-ancestors 'none'; "
        "form-action 'self'; img-src 'self' data: https:; font-src 'self' data:; "
        "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline' "
        "https://e.stayreadynow.org; connect-src 'self' https://e.stayreadynow.org "
        "https://*.arcgis.com https://*.fire.ca.gov https://*.conservation.ca.gov "
        "https://earthquake.usgs.gov; report-uri /api/csp-report"
    )
    personalized_response = (
        request.endpoint in {
            "risk_summary", "location_suggestions", "address_suggestions", "search_address",
            "location_resolve", "location_reverse", "api_explain_hazard",
            "api_cgs_map_layer", "api_dam_inundation_layer", "api_wildfire_zones",
            "api_flood_zones", "api_hazards", "api_hazard", "api_top_risks",
        }
        or bool(getattr(g, "contains_resident_location", False))
    )
    if request.endpoint == "static" and response.status_code in {200, 304}:
        if request.args.get("v"):
            response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        else:
            response.headers["Cache-Control"] = "public, max-age=3600"
    if personalized_response:
        response.headers["Cache-Control"] = "private, no-store, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        response.headers["X-Robots-Tag"] = "noindex, nofollow, noarchive"
    elif not PUBLIC_INDEXING_ENABLED:
        response.headers["X-Robots-Tag"] = "noindex, nofollow, noarchive"
    if IS_DEPLOYED:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if request.endpoint in {"api_ready", "api_health"}:
        response.headers["Cache-Control"] = "no-store"
    if request.endpoint == "location_suggestions" and request.method == "GET":
        response.headers["Deprecation"] = "true"
    return response


@app.before_request
def protect_state_changes():
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and not app.testing:
        csrf.protect(apply_exemptions=True)


@app.before_request
def protect_dataset_assets():
    if request.endpoint != "static" or not verified_datasets_required():
        return
    filename = posixpath.normpath(request.view_args["filename"]).casefold()
    if filename in MAP_DATA_FILES or filename.startswith((
        "processed/flood_by_zip/", "processed/wildfire_by_zip/",
    )):
        # These are inputs to the reviewed map API, not public downloads.
        abort(404)

DATA_SOURCES = [
    {
        "key": "flood",
        "label": "Flood data",
        "name": "FEMA",
        "full_name": "Federal Emergency Management Agency",
        "icon": "fa-house-flood-water",
    },
    {
        "key": "earthquake",
        "label": "Earthquake data",
        "name": "USGS",
        "full_name": "United States Geological Survey",
        "icon": "fa-mountain",
    },
    {
        "key": "wildfire",
        "label": "Wildfire data",
        "name": "CAL FIRE",
        "full_name": "California Department of Forestry and Fire Protection",
        "icon": "fa-fire",
    },
    {
        "key": "cgs",
        "label": "Mapped geologic zones",
        "name": "CGS",
        "full_name": "California Geological Survey",
        "icon": "fa-layer-group",
    },
]

HAZARD_DATA_PATH = os.path.join(BASE_DIR, "oakland.json")
RESULT_TOKEN_SESSION_KEY = "resident_result_token"
RESIDENT_STATE_TTL_SECONDS = 30 * 60
LOCATION_CANDIDATE_TTL_SECONDS = 10 * 60
RESIDENT_STATE_CACHE = create_ephemeral_store(RESIDENT_STATE_TTL_SECONDS)
HAZARD_LOCATION_OPTIONS = [
    {"value": "flatlands", "label": "Flatlands"},
    {"value": "hills", "label": "Hills"},
    {"value": "shoreline", "label": "Shoreline"},
    {"value": "other", "label": "Other"},
]
OAKLAND_HAZARD_GUIDANCE_ZIPS = {
    "94601", "94602", "94603", "94605", "94606", "94607",
    "94609", "94610", "94611", "94612", "94613", "94618",
    "94619", "94621",
}
CORE_DEMO_HAZARDS = {"flood", "wildfire", "earthquake"}
ADDITIONAL_HAZARD_LABELS = {
    "landslide": "Landslide",
    "sea_level_rise": "Sea level rise",
    "severe_weather": "Severe weather",
    "tsunami": "Tsunami",
    "dam_failure": "Dam failure",
    "drought": "Drought",
    "extreme_heat": "Extreme heat",
    "poor_air_quality": "Poor air quality",
    "utility_disruption": "Utility disruption",
    "high_wind": "High wind",
}
ADDITIONAL_HAZARD_CONTEXT = {
    "landslide": "Local plans may identify hillside, creek-bank, post-fire, or rain-triggered slope hazards. This is plan context until an official landslide GIS layer is checked.",
    "sea_level_rise": "Local plans may identify shoreline, groundwater, storm-surge, or coastal flooding concerns. This is long-term local context, not an address flood-zone match.",
    "severe_weather": "Local plans may identify heavy rain, storms, wind, drainage, and service-disruption issues that can affect recovery even outside mapped hazard zones.",
    "tsunami": "Local plans may identify shoreline or marina evacuation zones. This should be checked with official tsunami evacuation maps before making address-level claims.",
    "dam_failure": "Local plans may identify dam-inundation scenarios. This is important for evacuation planning but needs official inundation mapping for address-level precision.",
    "drought": "Local plans may identify water-supply, vegetation, fire-weather, or agricultural impacts. This is generally regional context rather than address-point exposure.",
    "extreme_heat": "Local plans may identify heat exposure, nighttime heat, public-health risk, and power/cooling needs. Household vulnerability can matter more than property location.",
    "poor_air_quality": "Local plans may identify wildfire smoke and air-quality impacts. This is often regional and health-specific rather than parcel-specific.",
    "utility_disruption": "Local plans may identify power, water, communication, fuel, or lifeline disruptions that shape preparedness and recovery after major hazards.",
    "high_wind": "Local plans may identify wind impacts, treefall, power outages, and wildfire spread conditions. This is generally weather/context guidance.",
}
ADDITIONAL_HAZARD_PRIORITY = {
    "Berkeley": ["landslide", "poor_air_quality", "extreme_heat", "utility_disruption", "tsunami", "sea_level_rise", "high_wind", "drought"],
    "Alameda": ["sea_level_rise", "tsunami", "dam_failure", "poor_air_quality", "extreme_heat"],
    "Oakland": ["landslide", "sea_level_rise", "severe_weather", "tsunami", "dam_failure", "drought"],
    "Fremont": ["landslide", "sea_level_rise", "tsunami", "severe_weather"],
    "Newark": ["sea_level_rise", "tsunami", "landslide", "severe_weather"],
    "Union City": ["landslide", "sea_level_rise", "tsunami", "severe_weather"],
    "Hayward": ["landslide", "sea_level_rise", "severe_weather"],
    "San Leandro": ["sea_level_rise", "landslide", "severe_weather"],
    "Dublin": ["landslide", "severe_weather", "dam_failure", "drought"],
    "Livermore": ["severe_weather", "landslide", "dam_failure", "drought"],
    "Pleasanton": ["severe_weather", "landslide", "dam_failure", "drought"],
}

CGS_MAP_LAYERS = {
    "alquist-priolo": {
        "dataset_id": "cgs_alquist_priolo_remote",
        "label": "CGS Alquist-Priolo Fault Zones",
        "color": "#c66a2b",
    },
    "liquefaction": {
        "dataset_id": "cgs_liquefaction_remote",
        "label": "CGS Liquefaction Zones",
        "color": "#2f7f9f",
    },
    "earthquake-landslide": {
        "dataset_id": "cgs_earthquake_landslide_remote",
        "label": "CGS Earthquake-Induced Landslide Zones",
        "color": "#8a6d3b",
    },
    "tsunami": {
        "dataset_id": "cgs_tsunami_hazard_area_remote",
        "label": "CGS Tsunami Hazard Areas",
        "color": "#2675a8",
    },
}
DAM_INUNDATION_MAP_LAYER = {
    "dataset_id": DAM_INUNDATION_DATASET_ID,
    "label": "Dam Failure Inundation",
    "color": "#7b4ab5",
}


def slugify_hazard_name(name):
    cleaned = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower())
    return cleaned.strip("-")


def coerce_priority_score(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def dedupe_steps(steps):
    ordered = []
    seen = set()
    for step in steps or []:
        normalized = (step or "").strip()
        if not normalized:
            continue
        step_key = normalized.lower()
        if step_key in seen:
            continue
        seen.add(step_key)
        ordered.append(normalized)
    return ordered


def load_hazard_dataset():
    # Normalize the dataset once at startup so routes and templates share the same structure.
    empty_dataset = {
        "hazards": [],
        "system_insights": {
            "how_oakland_prepares": [],
            "major_weaknesses": [],
            "key_recommendations": [],
        },
    }

    if not os.path.exists(HAZARD_DATA_PATH):
        logger.warning("Hazard dataset not found at %s", HAZARD_DATA_PATH)
        return empty_dataset

    try:
        with open(HAZARD_DATA_PATH, "r", encoding="utf-8") as source:
            raw_dataset = json.load(source)
    except Exception:
        logger.exception("Hazard dataset failed to load from %s", HAZARD_DATA_PATH)
        return empty_dataset

    normalized_hazards = []
    for hazard in raw_dataset.get("hazards", []):
        normalized = dict(hazard)
        normalized["priority_score"] = coerce_priority_score(hazard.get("priority_score"))
        normalized["slug"] = slugify_hazard_name(hazard.get("name"))
        normalized["action_steps"] = dedupe_steps(hazard.get("action_steps"))
        normalized["top_risks"] = dedupe_steps(hazard.get("top_risks"))
        normalized["locations"] = dedupe_steps(hazard.get("locations"))
        normalized["at_risk_groups"] = dedupe_steps(hazard.get("at_risk_groups"))
        normalized_hazards.append(normalized)

    system_insights = raw_dataset.get("system_insights") or empty_dataset["system_insights"]
    return {
        "hazards": normalized_hazards,
        "system_insights": {
            "how_oakland_prepares": dedupe_steps(system_insights.get("how_oakland_prepares")),
            "major_weaknesses": dedupe_steps(system_insights.get("major_weaknesses")),
            "key_recommendations": dedupe_steps(system_insights.get("key_recommendations")),
        },
    }


def normalize_user_profile(payload=None):
    payload = payload or {}
    housing = (payload.get("housing") or "").strip().lower()
    if housing not in {"renter", "homeowner"}:
        housing = ""

    location = (payload.get("location") or "").strip().lower()
    valid_locations = {item["value"] for item in HAZARD_LOCATION_OPTIONS}
    if location not in valid_locations:
        location = "other" if location else ""

    try:
        age = int(str(payload.get("age", "")).strip())
        if age < 0:
            age = None
    except (TypeError, ValueError):
        age = None

    return {
        "housing": housing,
        "age": age,
        "location": location,
    }


def get_resident_state():
    """Return short-lived server-side result state referenced by an opaque cookie token."""
    token = session.get(RESULT_TOKEN_SESSION_KEY)
    if not token or getattr(g, "state_unavailable", False):
        return {}
    try:
        state = RESIDENT_STATE_CACHE.get(token)
    except (RedisError, OSError):
        g.state_unavailable = True
        logger.warning("Saved resident state is temporarily unavailable.")
        return {}
    return dict(state) if isinstance(state, dict) else {}


def save_resident_state(state):
    """Rotate the opaque browser token and store resident data only in ephemeral server state."""
    previous_token = session.get(RESULT_TOKEN_SESSION_KEY)
    token = secrets.token_urlsafe(24)
    if not RESIDENT_STATE_CACHE.set(token, dict(state), timeout=RESIDENT_STATE_TTL_SECONDS):
        raise RedisError("Resident state was not saved.")
    if previous_token:
        try:
            RESIDENT_STATE_CACHE.delete(previous_token)
        except (RedisError, OSError):
            logger.warning("Previous resident state could not be removed before expiry.")
    session.clear()
    session[RESULT_TOKEN_SESSION_KEY] = token
    return token


def save_location_candidate(candidate):
    """Store candidate coordinates server-side; the browser receives only an opaque ID."""
    key = f"location-candidate:{candidate.candidate_id}"
    if not RESIDENT_STATE_CACHE.set(
        key,
        candidate.stored_payload(),
        timeout=LOCATION_CANDIDATE_TTL_SECONDS,
    ):
        raise RedisError("Location candidate was not saved.")
    return candidate.candidate_id


def get_location_candidate(candidate_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,80}", str(candidate_id or "")):
        return None
    payload = RESIDENT_STATE_CACHE.get(f"location-candidate:{candidate_id}")
    if not isinstance(payload, dict):
        return None
    try:
        return LocationCandidate.from_stored_payload(payload)
    except (KeyError, TypeError, ValueError):
        return None


def save_resolved_location(resolved, extra_state=None):
    """Persist the internal location contract with a 30-minute inactivity timeout."""
    state = {
        "zip_code": resolved.zip_code,
        "lat": resolved.latitude,
        "lon": resolved.longitude,
        "address": resolved.normalized_display_address,
        "input_address": resolved.normalized_display_address,
        "county": "Alameda County",
        "city": resolved.incorporated_jurisdiction,
        "unincorporated_community": resolved.unincorporated_community,
        "is_unincorporated": resolved.is_unincorporated,
        "jurisdiction": resolved.jurisdiction,
        "location_mode": "address" if resolved.match_type != "map_pin" else "map_pin",
        "location_match_type": resolved.match_type,
        "location_match_score": resolved.match_score,
        "location_precision": resolved.precision,
        "location_provider": resolved.provider,
        "boundary_version": resolved.boundary_version,
        "location_limitations": list(resolved.limitations),
        "household": "",
        "preparedness": "",
        "household_tags": [],
        "hazard_user_profile": {},
    }
    state.update(extra_state or {})
    return save_resident_state(state)


def update_resident_state(updates):
    state = get_resident_state()
    if not state:
        return False
    state.update(updates)
    token = session.get(RESULT_TOKEN_SESSION_KEY)
    try:
        return bool(RESIDENT_STATE_CACHE.set(token, state, timeout=RESIDENT_STATE_TTL_SECONDS))
    except (RedisError, OSError):
        logger.warning("Saved resident state could not be updated.")
        return False


def set_form_error(message):
    """Store only a non-sensitive one-time error in the signed browser cookie."""
    session["form_error"] = message


def is_oakland_hazard_context(zip_code=None, address=None):
    normalized_zip = str(zip_code or "").strip()
    normalized_address = (address or "").strip().lower()

    if normalized_address:
        if "oakland" in normalized_address:
            return True

        other_city_markers = (
            "berkeley", "alameda", "fremont", "hayward", "san leandro",
            "union city", "newark", "dublin", "pleasanton", "livermore",
            "castro valley", "san lorenzo", "emeryville", "piedmont",
        )
        if any(marker in normalized_address for marker in other_city_markers):
            return False

    return normalized_zip in OAKLAND_HAZARD_GUIDANCE_ZIPS


def get_oakland_guidance_error_context():
    return {
        "title": "Oakland Guidance Only",
        "error_heading": "Oakland-specific hazard guidance is limited to Oakland addresses",
        "error_message": "This hazard intelligence layer was built from Oakland planning data, so it only appears for Oakland locations.",
        "helper_message": "You can still use the countywide map, ZIP risk scoring, and resources for other Alameda County cities.",
    }


def get_saved_hazard_profile():
    return normalize_user_profile(get_resident_state().get("hazard_user_profile", {}))


def get_session_location_context():
    resident_state = get_resident_state()
    zip_code = resident_state.get("zip_code")
    address = resident_state.get("address")
    location_mode = resident_state.get("location_mode", "zip" if zip_code else "")
    authoritative_city = (
        resident_state.get("city")
        or resident_state.get("unincorporated_community")
        or (
            "Unincorporated Alameda County"
            if resident_state.get("is_unincorporated")
            else ""
        )
    )
    location_result = location_from_session({
        "input_address": resident_state.get("input_address"),
        "address": address,
        "zip_code": zip_code,
        "lat": resident_state.get("lat"),
        "lon": resident_state.get("lon"),
        "city": authoritative_city,
        "incorporated_jurisdiction": resident_state.get("city"),
        "county": resident_state.get("county"),
        "neighborhood": resident_state.get("neighborhood"),
        "census_tract": resident_state.get("census_tract"),
        "location_mode": location_mode,
    })
    has_precise_location = (
        location_mode in {"address", "map_pin"} and
        address and
        is_valid_coordinate(resident_state.get("lat"), resident_state.get("lon"))
    )
    if location_mode == "map_pin":
        precision_label = "Resident-placed map point"
    elif has_precise_location:
        precision_label = "Address point"
    elif zip_code:
        precision_label = "ZIP estimate"
    else:
        precision_label = "County fallback"
    return {
        "zip_code": zip_code,
        "address": address,
        "display_name": address or (f"ZIP {zip_code}" if zip_code else "No location selected"),
        "is_oakland": is_oakland_hazard_context(zip_code, address),
        "location_mode": location_mode,
        "has_precise_location": bool(has_precise_location),
        "is_unincorporated": resident_state.get("is_unincorporated") is True,
        "location_result": location_result.model_dump(),
        "city": location_result.city,
        "county": location_result.county,
        "precision_label": precision_label,
        "gis_status": "Address point ready for GIS checks" if has_precise_location else "No address-level GIS check available from ZIP-only input",
    }


def get_zip_risk_snapshot(zip_code):
    if not zip_code:
        return {}

    data = zip_risk_data.get(str(zip_code), {})
    if not data:
        return {}

    snapshot = {}
    csv_mappings = {
        "earthquake": ("Earthquake_Risk_Score", "Earthquake_Risk_Explanation"),
        "flood": ("Flood_Risk_Score", "Flood_Risk_Explanation"),
        "wildfire": ("Wildfire_Risk_Score", "Wildfire_Risk_Explanation"),
    }

    for slug, (score_key, explanation_key) in csv_mappings.items():
        try:
            score = float(data.get(score_key, 0) or 0)
        except (TypeError, ValueError):
            score = 0.0
        snapshot[slug] = {
            "score": score,
            "level": get_fallback_priority_band(score),
            "explanation": data.get(explanation_key, RISK_DATA_WARNING),
            "limitation": ZIP_FALLBACK_LIMITATION,
            "evidence_scope": "zip_fallback",
        }

    return snapshot


def get_zip_risk_snapshot_for_context(location_context):
    """Return legacy ZIP context only for an explicit ZIP-only search."""
    location_context = location_context or {}
    if location_context.get("location_mode") != "zip":
        return {}
    return get_zip_risk_snapshot(location_context.get("zip_code"))


def get_zip_risk_row_for_context(location_context):
    """Return the raw compatibility row only for an explicit ZIP-only search."""
    location_context = location_context or {}
    if location_context.get("location_mode") != "zip":
        return {}
    return zip_risk_data.get(str(location_context.get("zip_code") or ""), {})


def personalize_hazard(hazard, user, location_context=None):
    # Apply lightweight profile rules without mutating the canonical JSON dataset in memory.
    personalized = deepcopy(hazard)
    personalized["base_priority_score"] = coerce_priority_score(hazard.get("priority_score"))
    personalized["priority_score"] = personalized["base_priority_score"]
    personalized["personalization_notes"] = []
    # Raw JSON action strings are not publishable. Structured results replace
    # this field with validated Action Library records.
    personalized["action_steps"] = []

    user = normalize_user_profile(user)
    location_context = location_context or {}
    zip_risk_snapshot = (
        location_context.get("zip_risk_snapshot") or {}
        if location_context.get("location_mode") == "zip"
        else {}
    )
    local_risk = zip_risk_snapshot.get(personalized.get("slug"))

    if local_risk:
        personalized["local_risk_score"] = local_risk["score"]
        personalized["local_risk_level"] = local_risk["level"]
        personalized["local_risk_explanation"] = local_risk["explanation"]

        if local_risk["score"] >= 7:
            personalized["priority_score"] = min(personalized["priority_score"] + 2, 10)
            personalized["personalization_notes"].append(
                f"A legacy ZIP fallback signal placed {personalized['name'].lower()} higher in the list. "
                "This ranking does not determine exposure or safety for the address."
            )
        elif local_risk["score"] >= 4:
            personalized["priority_score"] = min(personalized["priority_score"] + 1, 10)
            personalized["personalization_notes"].append(
                f"A legacy ZIP fallback signal raised {personalized['name'].lower()} in the list. "
                "This ranking does not determine exposure or safety for the address."
            )

    if not any(user.values()):
        personalized["personalized_what_this_means_for_you"] = personalized.get("what_this_means_for_you", "")
        return personalized

    if user.get("location") == "hills" and personalized.get("slug") == "wildfire":
        personalized["priority_score"] = min(personalized["priority_score"] + 2, 10)
        personalized["personalization_notes"].append(
            "Wildfire priority was raised because you selected a hills location."
        )

    personalized["personalized_what_this_means_for_you"] = personalized.get("what_this_means_for_you", "")
    if personalized["personalization_notes"]:
        personalized["personalized_what_this_means_for_you"] = (
            f"{personalized['personalized_what_this_means_for_you']} "
            f"{' '.join(personalized['personalization_notes'])}"
        ).strip()

    return personalized


def get_all_hazards(user=None, location_context=None):
    user = normalize_user_profile(user)
    location_context = location_context or get_session_location_context()
    location_context["zip_risk_snapshot"] = get_zip_risk_snapshot_for_context(location_context)

    hazards = [personalize_hazard(hazard, user, location_context) for hazard in hazard_dataset.get("hazards", [])]
    location_result = location_from_session({
        **(location_context.get("location_result") or {}),
        "address": location_context.get("address"),
        "zip_code": location_context.get("zip_code"),
        "location_mode": location_context.get("location_mode"),
    })
    resident_state = get_resident_state()
    user_context = {
        "household": resident_state.get("household"),
        "preparedness": resident_state.get("preparedness"),
        "household_tags": resident_state.get("household_tags", []),
    }
    structured_results = build_hazard_results(
        hazards,
        location_result,
        location_context.get("zip_risk_snapshot") or {},
        user_context=user_context,
    )
    hazards_by_slug = {hazard.get("slug"): hazard for hazard in hazards}
    merged_hazards = []
    used_slugs = set()

    for result in structured_results:
        hazard = hazards_by_slug.get(result.hazard_id)
        if not hazard:
            hazard = {
                "name": result.label,
                "label": result.label,
                "slug": result.hazard_id,
                "priority_score": 0,
                "action_steps": [],
                "top_risks": [],
                "locations": [],
                "at_risk_groups": [],
            }
        merged_hazards.append(merge_structured_result(hazard, result))
        used_slugs.add(result.hazard_id)

    for hazard in sorted(hazards, key=lambda item: item.get("priority_score", 0), reverse=True):
        if hazard.get("slug") not in used_slugs:
            merged_hazards.append(hazard)

    return merged_hazards


def get_hazard_by_name(name, user=None, location_context=None):
    lookup_value = slugify_hazard_name(name)
    for hazard in get_all_hazards(user, location_context):
        if hazard.get("slug") == lookup_value or (hazard.get("name", "").strip().lower() == (name or "").strip().lower()):
            return hazard
    return None


def get_top_hazards_sorted_by_priority(user=None, location_context=None):
    return get_all_hazards(user, location_context)[:3]


def normalize_plan_name(value):
    return (value or "").strip().lower().replace(" ", "_").replace("-", "_")


def get_local_plan_for_context(location_context):
    city = (location_context or {}).get("city") or ""
    city_key = normalize_plan_name(city)
    if city_key in {
        "ashland",
        "castro_valley",
        "cherryland",
        "fairview",
        "hayward_acres",
        "san_lorenzo",
        "sunol",
    }:
        city_key = "unincorporated_alameda_county"
    if not city_key:
        return {}
    for plan in load_local_plans():
        if normalize_plan_name(plan.get("name")) == city_key:
            return plan
    return {}


def get_additional_local_hazards(location_context, shown_hazards=None, limit=6):
    plan = get_local_plan_for_context(location_context)
    publishable_review_statuses = {"beta_context_reviewed", "externally_reviewed"}
    if (
        not plan
        or plan.get("review_status") not in publishable_review_statuses
        or not plan.get("human_reviewer")
        or not plan.get("human_reviewed_at")
        or not plan.get("review_evidence")
    ):
        return []

    shown_hazards = {
        slugify_hazard_name(item.get("slug") or item.get("hazard_id") or item.get("name"))
        for item in shown_hazards or []
    }
    excluded = CORE_DEMO_HAZARDS | shown_hazards
    city = plan.get("name") or (location_context or {}).get("city") or "this jurisdiction"
    priority_order = ADDITIONAL_HAZARD_PRIORITY.get(city, [])
    priority_index = {hazard: index for index, hazard in enumerate(priority_order)}

    candidates = []
    for claim in plan.get("claim_records", []):
        if claim.get("publication_status") != "approved_for_context":
            continue
        if not all(
            claim.get(field)
            for field in (
                "hazard",
                "source_document",
                "pdf_page",
                "candidate_paraphrase",
                "source_status_label",
            )
        ):
            continue
        if claim.get("is_draft") and "draft" not in claim["source_status_label"].lower():
            continue
        hazard_id = claim["hazard"]
        normalized = slugify_hazard_name(hazard_id).replace("-", "_")
        if normalized in excluded or normalized == "all":
            continue
        label = ADDITIONAL_HAZARD_LABELS.get(normalized, hazard_id.replace("_", " ").title())
        source_reference = (
            f"{claim['source_document']}, PDF page {claim['pdf_page']}"
        )
        review_description = (
            "targeted English-beta citation review"
            if plan.get("review_status") == "beta_context_reviewed"
            else "named external review"
        )
        candidates.append({
            "hazard_id": normalized,
            "label": label,
            "scope_label": "Local plan context",
            "data_status_label": "Not checked by GIS",
            "review_status": plan.get("review_status", "draft"),
            "plan_name": plan.get("plan_name"),
            "plan_url": plan.get("url"),
            "source_status_label": claim["source_status_label"],
            "source_reference": source_reference,
            "is_draft": bool(claim.get("is_draft")),
            "finding": claim["candidate_paraphrase"],
            "why_shown": (
                f"{label} is included as jurisdiction planning context after "
                f"{review_description}; source: {source_reference}."
            ),
            "limitations": (
                f"{claim.get('limitation') or 'This is jurisdiction-level planning context.'} "
                "It is not an address-level GIS check, property finding, live alert, "
                "or overall risk rating."
            ),
            "next_step": ADDITIONAL_HAZARD_CONTEXT.get(normalized, "Review the local plan source and official guidance before making address-level claims."),
            "priority_rank": priority_index.get(normalized, 999),
        })

    candidates.sort(key=lambda item: (item["priority_rank"], item["label"]))
    return candidates[:limit]


def get_data_sources_context():
    """Expose separate provenance clocks; never collapse them into one date."""
    try:
        datasets = get_default_registry().all()
    except DatasetRegistryError:
        datasets = []
    source_checked_dates = [
        item.source_checked_at for item in datasets if item.source_checked_at
    ]
    reviewed_dates = [
        item.human_reviewed_at for item in datasets if item.human_reviewed_at
    ]
    return {
        "source_checked_at": (
            max(source_checked_dates).strftime("%B %-d, %Y")
            if source_checked_dates
            else "Not yet recorded"
        ),
        "dataset_effective_date": "Varies by dataset; open the source registry",
        "human_reviewed_at": (
            max(reviewed_dates).strftime("%B %-d, %Y")
            if reviewed_dates
            else "Mapped datasets not yet approved"
        ),
        "data_sources": DATA_SOURCES,
    }


def build_release_presentation(approvals):
    """Derive public release copy from the approval artifact, failing closed."""
    try:
        status = str(
            approvals["release_scopes"]["english_public_beta"]["status"]
        ).strip().lower()
    except (KeyError, TypeError):
        status = ""
    public_beta_approved = status == "approved"
    return {
        "release_label": "Public beta" if public_beta_approved else "Limited preview",
        "release_public_beta_approved": public_beta_approved,
    }


def get_release_presentation():
    try:
        approval_path = Path(BASE_DIR) / "data" / "release_approvals.json"
        approvals = json.loads(approval_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.exception("Release approval artifact could not be read; using preview label.")
        approvals = {}
    return build_release_presentation(approvals)


@app.context_processor
def inject_data_sources_context():
    context = get_data_sources_context()
    context["has_resident_result"] = bool(get_resident_state().get("zip_code"))
    context["public_indexing_enabled"] = PUBLIC_INDEXING_ENABLED
    context.update(get_release_presentation())
    return context

def is_valid_coordinate(lat, lon):
    return (
        lat is not None and
        lon is not None and
        COVERAGE_BOUNDS["min_lat"] <= lat <= COVERAGE_BOUNDS["max_lat"] and
        COVERAGE_BOUNDS["min_lon"] <= lon <= COVERAGE_BOUNDS["max_lon"]
    )


def load_risk_data():
    try:
        path = os.path.join(BASE_DIR, "static", "zip_risk_scores.csv")
        with open(path, "r", encoding="utf-8", newline="") as source:
            rows = csv.DictReader(source)
            return {
                str(row.get("ZIP") or "").strip(): {
                    key: value for key, value in row.items() if key != "ZIP"
                }
                for row in rows
                if str(row.get("ZIP") or "").strip()
            }
    except Exception:
        logger.exception("Risk CSV failed to load.")
        return {}


def safe_render(template_name, **context):
    base_context = get_data_sources_context()
    base_context.update(context)
    try:
        return render_template(template_name, **base_context)
    except TemplateNotFound:
        logger.exception("Template %s not found.", template_name)
        return render_template(
            "error.html",
            title="Page Unavailable",
            error_heading="This page is temporarily unavailable",
            error_message="Something went wrong, but your saved location and profile are still available.",
            helper_message="This page is temporarily unavailable. You can keep using the rest of the app.",
            **base_context
        ), 200


def normalize_public_text(value):
    text = str(value or "").strip()
    return text or None


def normalize_email(value):
    return str(value or "").strip().lower()


def safe_feedback_context(value):
    context = str(value or "").strip()
    return context if context in SAFE_PAGE_CONTEXTS else "feedback"


def safe_feedback_category(value):
    allowed = {item[0] for item in FEEDBACK_CATEGORIES}
    category = str(value or "").strip()
    return category if category in allowed else "general_feedback"


def feedback_redirect(status, page_context="feedback", category="general_feedback"):
    return redirect(url_for(
        "feedback",
        status=status,
        page_context=safe_feedback_context(page_context),
        category=safe_feedback_category(category),
    ))


def get_default_hazards():
    return [
        ("Earthquake", 0, RISK_DATA_WARNING),
        ("Flood", 0, RISK_DATA_WARNING),
        ("Wildfire", 0, RISK_DATA_WARNING),
    ]


def get_default_recommended_actions():
    return {
        "hazard_name": "General preparedness",
        "risk_level": "General",
        "score": 0.0,
        "explanation": RISK_DATA_WARNING,
        "steps": get_action_items(GENERAL_CHECKLIST_IDS[:4]),
    }


zip_risk_data = load_risk_data()
hazard_dataset = load_hazard_dataset()

def get_zip_from_coordinates(lat, lon, zip_geojson_file="static/zipbound.geojson"):
    """
    Return the correct ZIP code based on coordinates using your ZIP boundaries.
    """
    if not is_valid_coordinate(lat, lon):
        return None

    point = Point(lon, lat)

    try:
        with open(os.path.join(BASE_DIR, zip_geojson_file), "r", encoding="utf-8") as f:
            zip_data = json.load(f)

        for feature in zip_data.get("features", []):
            geom = feature.get("geometry")
            props = feature.get("properties", {})
            if not geom:
                continue
            polygon = shape(geom)
            if polygon.contains(point):
                for field in ["ZCTA5CE10", "ZIP", "ZIPCODE", "zip_code", "ZIP_CODE"]:
                    zip_code = props.get(field)
                    if zip_code:
                        return str(zip_code)
    except Exception:
        logger.exception("ZIP boundary lookup failed.")
    return None


def canonicalize_geocoded_address(input_address, geocoder_address, verified_zip):
    """Build a resident-facing address without trusting geocoder ranges or ZIP labels."""
    components = [
        component.strip()
        for component in str(geocoder_address or "").split(",")
        if component.strip()
    ]
    if not components:
        return str(input_address or "").strip()

    input_house = re.match(r"^\s*(\d+[A-Za-z]?)\b", str(input_address or ""))
    raw_house = re.fullmatch(r"\d+(?:\s*[;/-]\s*\d+)*", components[0])
    if input_house and raw_house:
        components[0] = input_house.group(1)

    # Some legacy geocoder responses separate the house number and street.
    if len(components) > 1 and re.fullmatch(r"\d+[A-Za-z]?", components[0]):
        components[0] = f"{components[0]} {components[1]}"
        del components[1]

    zip_replaced = False
    if verified_zip:
        for index, component in enumerate(components):
            if re.fullmatch(r"\d{5}(?:-\d{4})?", component):
                components[index] = str(verified_zip)
                zip_replaced = True
                break
        if not zip_replaced:
            country_index = next(
                (index for index, value in enumerate(components) if value.lower() in {"united states", "usa"}),
                len(components),
            )
            components.insert(country_index, str(verified_zip))

    return ", ".join(components)


# --- County-authoritative location compatibility helpers ---
def geocode_zip(zip_code):
    """Return a representative point of the local ZIP polygon when available."""
    try:
        boundary = get_zip_boundary(zip_code)
        if boundary:
            center = shape(boundary["features"][0]["geometry"]).representative_point()
            return center.y, center.x
    except Exception:
        logger.exception("Local ZIP centroid lookup failed.")
    return None, None


def remote_overlay_point():
    """Use the saved location or the public example ZIP's representative point."""
    state = get_resident_state()
    if state:
        return state.get("lat"), state.get("lon")
    return geocode_zip("94601")


def geocode_address(address_query):
    """
    Compatibility adapter for internal callers.

    It deliberately returns no result for ambiguous input. New clients should
    use the candidate/resolve APIs and require resident confirmation.
    """
    try:
        candidates = suggest_locations(address_query, limit=2)
        if len(candidates) != 1:
            return None
        resolved = resolve_candidate(candidates[0])
        return (
            resolved.latitude,
            resolved.longitude,
            resolved.zip_code,
            resolved.normalized_display_address,
        )
    except (LocationServiceError, UnsupportedLocationInput):
        logger.info("County-authoritative address lookup did not produce a safe match.")
    except Exception:
        logger.exception("Unexpected county address lookup error.")
    return None

def clean_address_input(address):
    """Clean and standardize address input"""
    # Remove extra spaces and normalize
    address = re.sub(r'\s+', ' ', address.strip())
    
    # Expand common abbreviations
    address = re.sub(r'\bst\b', 'street', address, flags=re.IGNORECASE)
    address = re.sub(r'\bave\b', 'avenue', address, flags=re.IGNORECASE)
    address = re.sub(r'\bblvd\b', 'boulevard', address, flags=re.IGNORECASE)
    address = re.sub(r'\bdr\b', 'drive', address, flags=re.IGNORECASE)
    address = re.sub(r'\brd\b', 'road', address, flags=re.IGNORECASE)
    address = re.sub(r'\bct\b', 'court', address, flags=re.IGNORECASE)
    address = re.sub(r'\bpl\b', 'place', address, flags=re.IGNORECASE)
    
    return address

def extract_zip_from_address(full_address):
    """Extract ZIP code from geocoded address"""
    if not full_address:
        return None
    # Look for 5-digit ZIP code pattern
    zip_match = re.search(r'\b(\d{5})\b', full_address)
    if zip_match:
        return zip_match.group(1)
    return None


class AmbiguousLocationInput(ValueError):
    pass


def resolve_address_input(address, candidate_id=""):
    """Resolve a confirmed candidate or require confirmation for ambiguity."""
    candidate = get_location_candidate(candidate_id) if candidate_id else None
    if candidate is None:
        candidates = suggest_locations(address, limit=5)
        if len(candidates) > 1:
            for item in candidates:
                save_location_candidate(item)
            raise AmbiguousLocationInput(
                "More than one address matches. Choose a suggested address before continuing."
            )
        candidate = candidates[0] if candidates else None
    if candidate is None:
        raise UnsupportedLocationInput(
            "No county address-point match was found. Use ZIP fallback or place a map pin."
        )
    return resolve_candidate(candidate)

@app.route("/form", methods=["POST"])
@rate_limit(20, 60)
def process_form():
    try:
        example = request.form.get("example_location") == "oakland-city-hall"
        zip_code = "" if example else request.form.get("zip_code", "").strip()
        address = EXAMPLE_ADDRESS if example else request.form.get("address", "").strip()

        final_zip = None
        lat = lon = None
        location_mode = ""

        if zip_code:
            if not valid_zip(zip_code):
                set_form_error("Invalid ZIP code. Please enter a 5-digit number.")
                return redirect(url_for("home"))
            if zip_code not in zip_risk_data and not get_zip_boundary(zip_code):
                set_form_error(f"ZIP code {zip_code} is outside our coverage area.")
                return redirect(url_for("home"))
            final_zip = zip_code
            lat, lon = geocode_zip(zip_code)
            location_mode = "zip"

        elif address:
            if not valid_address(address):
                set_form_error("Invalid address. Please enter a proper street address.")
                return redirect(url_for("home"))

            try:
                resolved_location = resolve_address_input(
                    address,
                    request.form.get("location_candidate_id", "").strip(),
                )
            except (UnsupportedLocationInput, AmbiguousLocationInput) as error:
                set_form_error(str(error))
                return redirect(url_for("home"))
            except (LocationServiceError, requests.RequestException):
                set_form_error(
                    "Official boundary verification is temporarily unavailable. No result was created."
                )
                return redirect(url_for("home"))

            lat = resolved_location.latitude
            lon = resolved_location.longitude
            zip_from_address = resolved_location.zip_code

            if not valid_zip(zip_from_address):
                set_form_error("We found the location, but could not verify a supported ZIP code.")
                return redirect(url_for("home"))

            final_zip = zip_from_address
            location_mode = "address"
        else:
            set_form_error("Please enter a ZIP code or address.")
            return redirect(url_for("home"))

        household = (request.form.get("household") or "").strip()
        preparedness = (request.form.get("preparedness") or "").strip()
        household_tags = request.form.getlist("household_tags")
        if (
            len(household) > 40
            or len(preparedness) > 40
            or len(household_tags) > 12
            or any(len(tag) > 40 or not valid_short_query(tag) for tag in household_tags)
        ):
            set_form_error("One or more optional household fields were too long or invalid.")
            return redirect(url_for("home"))

        extra_state = {
            "household": household,
            "preparedness": preparedness,
            "household_tags": household_tags,
        }
        if location_mode == "address":
            if not is_valid_coordinate(lat, lon):
                set_form_error("The matched point is outside our supported area. Try another address.")
                return redirect(url_for("home"))
            if example:
                extra_state["is_example_location"] = True
            save_resolved_location(resolved_location, extra_state)
        else:
            save_resident_state({
                **extra_state,
                "zip_code": final_zip,
                "lat": lat,
                "lon": lon,
                "input_address": zip_code,
                "county": "Alameda County",
                "location_mode": "zip",
            })

        return redirect(url_for("risk_summary"))
    except (RedisError, OSError):
        set_form_error("We could not save this location. Please try again in a moment.")
        return redirect(url_for("home"))
    except HTTPException:
        raise
    except Exception:
        logger.error("Unexpected error processing the location form.")
        set_form_error("We could not process that request. Please try entering the location again.")
        return redirect(url_for("home"))


# Remove the enhanced_form route since we're consolidating into one route

# AP
# Error handling route for better user experience
@app.errorhandler(404)
def not_found_error(error):
    return safe_render(
        "error.html",
        title="Page Not Found",
        error_heading="Page not found",
        error_message="This page may have moved or the link may be out of date.",
        helper_message="Return to the address check or explore the county map.",
    ), 404

@app.errorhandler(500)
def internal_error(error):
    return safe_render(
        "error.html",
        title="Temporary Error",
        error_heading="Something went wrong",
        error_message="StayReady could not complete that request.",
        helper_message="Return home and try again in a moment.",
    ), 500


@app.errorhandler(Exception)
def handle_unexpected_error(error):
    if isinstance(error, HTTPException):
        return error
    logger.error("Unhandled %s in endpoint %s.", type(error).__name__, request.endpoint)
    return internal_error(error)


@app.errorhandler(CSRFError)
def expired_form(error):
    message = "This form expired or could not be verified. Refresh the page and try again."
    if request.path.startswith("/api/"):
        return jsonify({"error": message}), 400
    return safe_render(
        "error.html", title="Form expired", error_heading="Please refresh the form",
        error_message=message, helper_message="Use your browser’s Back button, then reload the form.",
    ), 400


@app.errorhandler(RedisError)
def unavailable_state(error):
    g.state_unavailable = True
    message = "Saved location services are temporarily unavailable. Try again in a moment."
    if request.path.startswith("/api/"):
        return jsonify({"error": message}), 503
    return safe_render("error.html", error_message=message), 503


@app.route("/search-address", methods=["POST"])
@rate_limit(20, 60)
def search_address():
    """Deprecated coordinate-free adapter for pre-v2 clients."""
    response = address_suggestions()
    if isinstance(response, tuple):
        body, status = response
        body.headers["Deprecation"] = "true"
        body.headers["Link"] = '</api/location/suggestions>; rel="successor-version"'
        return body, status
    response.headers["Deprecation"] = "true"
    response.headers["Link"] = '</api/location/suggestions>; rel="successor-version"'
    return response


# API endpoint for address suggestions (optional autocomplete)
@app.route("/api/address-suggestions")
def address_suggestions():
    response = location_suggestions()
    if isinstance(response, tuple):
        body, status = response
        body.headers["Deprecation"] = "true"
        body.headers["Link"] = '</api/location/suggestions>; rel="successor-version"'
        return body, status
    response.headers["Deprecation"] = "true"
    response.headers["Link"] = '</api/location/suggestions>; rel="successor-version"'
    return response


@app.route("/api/location/suggestions", methods=["GET", "POST"])
@rate_limit(30, 60)
def location_suggestions():
    if request.method == "POST" and request.is_json:
        payload = request.get_json(silent=True)
        query = payload.get("query") if isinstance(payload, dict) else None
    else:
        query = request.args.get("q") or request.form.get("address")
    if not isinstance(query, str) or not valid_address(query):
        return jsonify({"candidates": [], "error": "Enter a complete street address."}), 400
    try:
        candidates = suggest_locations(query.strip(), limit=5)
    except UnsupportedLocationInput as error:
        return jsonify({
            "candidates": [],
            "error": str(error),
            "fallbacks": ["zip"],
        }), 422
    except (LocationServiceError, requests.RequestException):
        logger.warning("County address suggestions are unavailable.")
        return jsonify({
            "candidates": [],
            "error": "Address lookup is temporarily unavailable.",
            "fallbacks": ["zip", "map_pin"],
        }), 503
    for candidate in candidates:
        save_location_candidate(candidate)
    return jsonify({
        "candidates": [candidate.public_payload() for candidate in candidates],
        "requires_selection": len(candidates) != 1,
        "fallbacks": ["zip", "map_pin"] if not candidates else [],
    })


@app.post("/api/location/resolve")
@rate_limit(20, 60)
def location_resolve():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A location request is required."}), 400
    candidate = get_location_candidate(payload.get("candidate_id"))
    if candidate is None and payload.get("mode") == "map_pin":
        coordinates = valid_coordinate_pair(
            payload.get("latitude"),
            payload.get("longitude"),
            COVERAGE_BOUNDS,
        )
        if not coordinates:
            return jsonify({"error": "A valid map pin is required."}), 400
        lat, lon = coordinates
        candidate = LocationCandidate(
            candidate_id=secrets.token_urlsafe(18),
            display_label="Resident-confirmed map pin",
            latitude=lat,
            longitude=lon,
            zip_code=get_zip_from_coordinates(lat, lon) or "",
            provider="resident_map_pin",
            match_type="map_pin",
            match_score=100,
            limitations=(
                "This result uses a resident-placed point, not a verified street address.",
            ),
        )
    if candidate is None:
        return jsonify({
            "error": "That address match expired. Search and confirm the address again."
        }), 410
    try:
        resolved = resolve_candidate(candidate)
    except UnsupportedLocationInput as error:
        return jsonify({"error": str(error), "fallbacks": ["zip"]}), 422
    except (LocationServiceError, requests.RequestException):
        logger.warning("Official jurisdiction boundary verification failed.")
        return jsonify({
            "error": "Jurisdiction verification is temporarily unavailable. No result was created."
        }), 503
    if not valid_zip(resolved.zip_code):
        return jsonify({"error": "A supported ZIP could not be confirmed for this point. Try a nearby pin or an address."}), 422
    result_token = save_resolved_location(resolved)
    return jsonify({
        "result_token": result_token,
        "display_label": resolved.normalized_display_address,
        "precision": resolved.precision,
        "jurisdiction": resolved.jurisdiction,
    })


@app.post("/api/location/reverse")
@rate_limit(10, 60)
def location_reverse():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A location request is required."}), 400
    coordinates = valid_coordinate_pair(
        payload.get("latitude"),
        payload.get("longitude"),
        COVERAGE_BOUNDS,
    )
    if not coordinates:
        return jsonify({"error": "Current location is outside the supported area."}), 400
    try:
        candidate = nearest_address_candidate(*coordinates)
        if candidate is None:
            # Verify the point is in-county before offering map-pin placement.
            resolve_jurisdiction(*coordinates)
            return jsonify({
                "candidate": None,
                "map_pin_available": True,
                "message": "No county address point was found within 150 meters.",
            }), 404
    except UnsupportedLocationInput as error:
        return jsonify({"error": str(error)}), 422
    except (LocationServiceError, requests.RequestException):
        logger.warning("Backend reverse location lookup failed.")
        return jsonify({"error": "Location lookup is temporarily unavailable."}), 503
    save_location_candidate(candidate)
    return jsonify({
        "candidate": candidate.public_payload(),
        "requires_selection": True,
    })
def get_risk_level(score):
    """Legacy action-selection band; never use this as a public exposure claim."""
    if score >= 7:
        return "High"
    elif score >= 4:
        return "Moderate"
    else:
        return "Low"


def get_fallback_priority_band(score):
    """Describe a legacy numeric value without presenting it as hazard exposure."""
    if score >= 7:
        return "Higher fallback priority"
    if score >= 4:
        return "Middle fallback priority"
    return "Lower fallback priority"


GENERAL_CHECKLIST_IDS = [
    "emergency_water_supply",
    "portable_go_bag",
    "alternate_evacuation_routes",
    "alameda_ac_alert",
    "family_communication_plan",
]

HAZARD_ACTION_IDS = {
    "wildfire": {
        "high": ["wildfire_multiple_alerts", "alternate_evacuation_routes", "portable_go_bag", "wildfire_reduce_debris"],
        "moderate": ["wildfire_multiple_alerts", "portable_go_bag", "alternate_evacuation_routes", "wildfire_reduce_debris"],
        "low": ["wildfire_multiple_alerts", "portable_go_bag", "family_communication_plan", "emergency_water_supply"],
    },
    "flood": {
        "high": ["flood_higher_ground", "flood_raise_documents", "emergency_water_supply", "flood_avoid_water"],
        "moderate": ["flood_higher_ground", "flood_raise_documents", "emergency_water_supply", "flood_avoid_water"],
        "low": ["emergency_water_supply", "family_communication_plan", "alameda_ac_alert", "flood_higher_ground"],
    },
    "earthquake": {
        "high": ["earthquake_secure_heavy_items", "earthquake_safe_locations", "portable_go_bag", "earthquake_drill"],
        "moderate": ["earthquake_secure_heavy_items", "earthquake_safe_locations", "portable_go_bag", "earthquake_drill"],
        "low": ["portable_go_bag", "earthquake_safe_locations", "family_communication_plan", "earthquake_drill"],
    },
}


def get_action_items(item_ids):
    items = []
    for action in select_action_ids(item_ids):
        payload = action.model_dump(mode="json")
        payload["id"] = action.action_id
        payload["label"] = action.instruction
        items.append(payload)
    return items


def get_action_steps(hazard_type, risk_level):
    """Return deterministic preparedness steps for a hazard and risk level."""
    hazard_key = (hazard_type or "").strip().lower()
    normalized_level = (risk_level or "").strip().lower()
    if normalized_level == "very high":
        normalized_level = "high"
    hazard_steps = HAZARD_ACTION_IDS.get(hazard_key, {})
    action_ids = hazard_steps.get(normalized_level) or GENERAL_CHECKLIST_IDS[:4]
    return get_action_items(action_ids)


@lru_cache(maxsize=8)
def load_geojson_file(filename):
    """Helper function to load geojson files safely"""
    filepath = os.path.join(BASE_DIR, "static", filename)
    logger.info("Loading GeoJSON from %s", filepath)

    if not os.path.exists(filepath):
        logger.warning("GeoJSON file does not exist: %s", filepath)
        return None

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        logger.exception("Error decoding GeoJSON file %s", filepath)
        return None
    except Exception:
        logger.exception("Unexpected error loading GeoJSON file %s", filepath)
        return None


def usable_geojson_layer(data):
    if (
        not isinstance(data, dict)
        or data.get("type") != "FeatureCollection"
        or not isinstance(data.get("features"), list)
        or not data.get("features")
    ):
        return False
    for feature in data["features"]:
        try:
            geometry = shape(feature.get("geometry", {}))
        except Exception:
            continue
        if not geometry.is_empty and geometry.is_valid:
            return True
    return False


def map_dataset_publication_gate(dataset_id, source, *, filtered):
    """Return the registry decision and a safe empty payload when publication is blocked."""
    try:
        decision = GeospatialEvidenceService(
            project_root=BASE_DIR
        ).publication_decision(dataset_id)
    except DatasetRegistryError:
        return None, {
            "type": "FeatureCollection",
            "features": [],
            "source": source,
            "feature_count": 0,
            "filtered": filtered,
            "data_status": "data_unavailable",
            "map_data_status": "data_unavailable",
            "address_match_status": "not_checked",
            "publication_status": "registry_unavailable",
            "message": "The registered map source is unavailable — not displayed.",
        }
    if decision["publishable"]:
        return decision, None
    return decision, {
        "type": "FeatureCollection",
        "features": [],
        "source": source,
        "source_url": decision["source_url"],
        "dataset_id": decision["dataset_id"],
        "dataset_version": decision["dataset_version"],
        "dataset_review_status": decision["dataset_review_status"],
        "feature_count": 0,
        "filtered": filtered,
        "data_status": "not_checked",
        "map_data_status": "not_checked",
        "address_match_status": "not_checked",
        "publication_status": decision["publication_status"],
        "limitations": [
            decision["message"],
            "Withheld map data does not establish low hazard or safety.",
        ],
        "message": decision["message"],
    }


def geojson_feature_bounds(feature):
    try:
        return shape(feature.get("geometry", {})).bounds
    except Exception:
        return None


def bounds_intersect(a, b):
    if not a or not b:
        return False
    minx, miny, maxx, maxy = a
    other_minx, other_miny, other_maxx, other_maxy = b
    return not (maxx < other_minx or minx > other_maxx or maxy < other_miny or miny > other_maxy)


def get_geojson_bounds(data):
    bounds = None
    for feature in (data or {}).get("features", []):
        feature_bounds = geojson_feature_bounds(feature)
        if not feature_bounds:
            continue
        if bounds is None:
            bounds = feature_bounds
        else:
            bounds = (
                min(bounds[0], feature_bounds[0]),
                min(bounds[1], feature_bounds[1]),
                max(bounds[2], feature_bounds[2]),
                max(bounds[3], feature_bounds[3]),
            )
    return bounds


def expand_bounds(bounds, padding=0.025):
    if not bounds:
        return None
    return (
        bounds[0] - padding,
        bounds[1] - padding,
        bounds[2] + padding,
        bounds[3] + padding,
    )


def build_filter_bounds(zip_code=None, lat=None, lon=None, prefer_point=False):
    bounds = None
    if zip_code and not prefer_point:
        zip_boundary = get_zip_boundary(str(zip_code))
        bounds = get_geojson_bounds(zip_boundary)

    try:
        if lat is not None and lon is not None:
            lat_value = float(lat)
            lon_value = float(lon)
            point_bounds = (lon_value - 0.03, lat_value - 0.03, lon_value + 0.03, lat_value + 0.03)
            bounds = point_bounds if bounds is None else (
                min(bounds[0], point_bounds[0]),
                min(bounds[1], point_bounds[1]),
                max(bounds[2], point_bounds[2]),
                max(bounds[3], point_bounds[3]),
            )
    except (TypeError, ValueError):
        pass

    return expand_bounds(bounds, padding=0.01)


def _simplify_geojson_feature(feature, tolerance=0.00008):
    try:
        geometry = shape(feature.get("geometry", {}))
        simplified = geometry.simplify(tolerance, preserve_topology=True)
        if simplified.is_empty or not simplified.is_valid:
            return feature
        return {
            **feature,
            "geometry": mapping(simplified),
        }
    except Exception:
        return feature


def filter_geojson_by_bounds(data, filter_bounds, max_features=120, simplify=False):
    if not data:
        return {"type": "FeatureCollection", "features": []}
    if not filter_bounds:
        return {
            **data,
            "features": data.get("features", [])[:max_features],
        }
    filtered_features = [
        feature for feature in data.get("features", [])
        if bounds_intersect(geojson_feature_bounds(feature), filter_bounds)
    ]
    if simplify:
        filtered_features = [
            _simplify_geojson_feature(feature)
            for feature in filtered_features[:max_features]
        ]
    else:
        filtered_features = filtered_features[:max_features]
    return {
        "type": "FeatureCollection",
        "features": filtered_features,
    }

def get_zip_boundary(zip_code):
    """Get ZIP boundary from zipbound.geojson"""
    try:
        zipbound_data = load_geojson_file("zipbound.geojson")
        if zipbound_data:
            for feature in zipbound_data.get('features', []):
                props = feature.get('properties', {})
                zip_fields = ['ZCTA5CE10', 'ZIP', 'ZIPCODE', 'zip_code', 'ZIP_CODE']
                for field in zip_fields:
                    if str(props.get(field) or "") == zip_code:
                        return {
                            "type": "FeatureCollection",
                            "features": [feature]
                        }
    except Exception:
        logger.exception("ZIP boundary lookup failed.")
    return None

# --- Home Page ---
@app.route("/")
def home():
    error = session.pop("form_error", None)
    location_context = get_session_location_context()
    verified_datasets_only = verified_datasets_required()
    verified_layer_count = 0
    if verified_datasets_only:
        try:
            verified_layer_count = sum(item.status == "verified" for item in get_default_registry().all())
        except DatasetRegistryError:
            logger.warning("The homepage could not read verified dataset availability.")
    return safe_render(
        "home.html",
        error=error,
        form_data=None,
        location_context=location_context,
        update_form=UpdateInterestForm(prefix="updates"),
        update_status=request.args.get("updates", ""),
        submissions_enabled=get_submission_config_status()["configured"],
        verified_datasets_only=verified_datasets_only,
        verified_layer_count=verified_layer_count,
    )


@app.post("/updates/subscribe")
@form_rate_limit(
    5,
    10 * 60,
    "home",
    {"updates": "rate_limited"},
    anchor="#updates",
)
def subscribe_updates():
    form = UpdateInterestForm(prefix="updates")
    if not form.validate_on_submit():
        flash(
            "Please check the update signup fields and try again. No information was saved.",
            "error",
        )
        return redirect(url_for("home") + "?updates=invalid#updates")

    if form.website.data:
        return redirect(url_for("home") + "?updates=success#updates")

    now = datetime.now(timezone.utc).isoformat()
    saved = save_email_interest({
        "email": normalize_email(form.email.data),
        "location": normalize_public_text(form.location.data),
        "user_type": normalize_public_text(form.user_type.data),
        "consent_version": UPDATE_CONSENT_VERSION,
        "consented_at": now,
        "subscription_status": "subscribed",
        "source": "homepage",
        "updated_at": now,
    })
    if not saved:
        status = get_submission_config_status()
        logger.warning(
            "Update signup failed. Submission backend configured=%s.",
            status["configured"],
        )
        flash(
            "Update signup is temporarily unavailable. Please try again later.",
            "error",
        )
        return redirect(url_for("home") + "?updates=unavailable#updates")

    flash("Your signup was saved.", "success")
    return redirect(url_for("home") + "?updates=success#updates")


@app.get("/feedback")
def feedback():
    page_context = safe_feedback_context(request.args.get("page_context"))
    category = safe_feedback_category(request.args.get("category"))
    feedback_form = FeedbackForm(
        prefix="feedback",
        data={"page_context": page_context, "category": category},
    )
    organization_form = OrganizationInterestForm(
        prefix="organization",
        data={"page_context": page_context},
    )
    return safe_render(
        "feedback.html",
        feedback_form=feedback_form,
        organization_form=organization_form,
        page_context=page_context,
        submission_status=request.args.get("status", ""),
        submissions_enabled=get_submission_config_status()["configured"],
    )


@app.post("/feedback")
@form_rate_limit(
    5,
    10 * 60,
    "feedback",
    {"status": "rate_limited"},
)
def submit_feedback():
    is_feedback = request.form.get("feedback-form_kind") == "feedback"
    is_organization = request.form.get("organization-form_kind") == "organization"

    if is_feedback:
        form = FeedbackForm(prefix="feedback")
        page_context = safe_feedback_context(form.page_context.data)
        category = safe_feedback_category(form.category.data)
        if not form.validate_on_submit():
            return feedback_redirect("invalid", page_context, category)
        if form.website.data:
            return feedback_redirect("success", page_context, category)

        retention_days = 730 if category in {
            "organization_demo",
            "partnership_sponsorship",
        } else 365
        saved = save_feedback_submission({
            "submission_category": category,
            "admin_tag": FEEDBACK_ADMIN_TAGS[category],
            "name": normalize_public_text(form.name.data),
            "email": normalize_email(form.email.data) or None,
            "organization": None,
            "role": None,
            "interest_type": None,
            "message": form.message.data.strip(),
            "page_context": page_context,
            "review_status": "new",
            "retention_expires_at": (
                datetime.now(timezone.utc) + timedelta(days=retention_days)
            ).isoformat(),
        })
        if not saved:
            status = get_submission_config_status()
            logger.warning(
                "Feedback submission failed. Submission backend configured=%s.",
                status["configured"],
            )
        else:
            flash("Your feedback was saved for review.", "success")
        return feedback_redirect(
            "success" if saved else "unavailable",
            page_context,
            category,
        )

    if is_organization:
        form = OrganizationInterestForm(prefix="organization")
        page_context = safe_feedback_context(form.page_context.data)
        if not form.validate_on_submit():
            return feedback_redirect("organization_invalid", page_context)
        if form.website.data:
            return feedback_redirect("organization_success", page_context)

        interest_type = form.interest_type.data
        admin_tag = (
            "partnership"
            if interest_type in {"sponsorship", "partnership"}
            else "organization_lead"
        )
        saved = save_feedback_submission({
            "submission_category": "community_interest",
            "admin_tag": admin_tag,
            "name": form.name.data.strip(),
            "email": normalize_email(form.email.data),
            "organization": form.organization.data.strip(),
            "role": form.role.data.strip(),
            "interest_type": interest_type,
            "message": form.message.data.strip(),
            "page_context": page_context,
            "review_status": "new",
            "retention_expires_at": (
                datetime.now(timezone.utc) + timedelta(days=730)
            ).isoformat(),
        })
        if not saved:
            status = get_submission_config_status()
            logger.warning(
                "Organization submission failed. Submission backend configured=%s.",
                status["configured"],
            )
        else:
            flash("Your organization inquiry was saved for review.", "success")
        return feedback_redirect(
            "organization_success" if saved else "unavailable",
            page_context,
        )

    return feedback_redirect("invalid")


@app.get("/contact")
def contact():
    return redirect(url_for("feedback"), code=302)


@app.route("/hazards/profile", methods=["POST"])
def save_hazard_profile():
    profile = normalize_user_profile(request.form)
    # Exact age is intentionally not collected or retained.
    profile["age"] = None
    update_resident_state({"hazard_user_profile": profile})

    next_url = request.form.get("next_url", "").strip()
    return redirect(safe_next_url(next_url, "hazards_dashboard"))


@app.route("/hazards")
def hazards_dashboard():
    user_profile = get_saved_hazard_profile()
    location_context = get_session_location_context()
    location_context["zip_risk_snapshot"] = get_zip_risk_snapshot_for_context(location_context)
    hazards = get_all_hazards(user_profile, location_context)
    additional_hazards = get_additional_local_hazards(location_context, hazards)
    return safe_render(
        "hazards_dashboard.html",
        library=build_hazard_library(hazards, location_context, additional_hazards),
    )


@app.route("/hazards/<name>")
def hazard_detail(name):
    user_profile = get_saved_hazard_profile()
    location_context = get_session_location_context()
    location_context["zip_risk_snapshot"] = get_zip_risk_snapshot_for_context(location_context)
    hazard = get_hazard_by_name(name, user_profile, location_context)
    if not hazard:
        return safe_render(
            "error.html",
            title="Hazard Not Found",
            error_heading="Hazard not found",
            error_message="We could not find that hazard profile, but the rest of the app is still available.",
            helper_message="Return to the hazard dashboard to browse the ranked hazard list."
        ), 404

    return safe_render(
        "hazard_detail.html",
        guide=build_hazard_detail_guide(hazard, location_context),
    )



# --- Optional: Redirect old form GET requests ---
@app.route("/form", methods=["GET"])
def redirect_form():
    """Redirect old form page requests to home"""
    return redirect(url_for("home"))




# --- Risk Summary Page ---
@app.route("/risk_summary")
def risk_summary():
    resident_state = get_resident_state()
    zip_code = resident_state.get("zip_code")
    if not zip_code:
        return safe_render(
            "risk_summary.html",
            empty_state=True,
            state_unavailable=getattr(g, "state_unavailable", False),
            warning_message=None,
            prevent_indexing=True,
        ), 503 if getattr(g, "state_unavailable", False) else 200
    warning_message = None
    location_context = get_session_location_context()
    location_context["zip_risk_snapshot"] = get_zip_risk_snapshot_for_context(location_context)
    all_structured_hazards = get_all_hazards(get_saved_hazard_profile(), location_context)
    summary_map_layers = []
    for hazard in all_structured_hazards:
        hazard_id = hazard.get("slug") or hazard.get("hazard_id")
        if hazard.get("hazard_exposure") in {"mapped_match", "proximity_context"}:
            summary_map_layers.append({
                "flood": "flood",
                "wildfire": "wildfire",
                "earthquake": "earthquake",
                "dam-failure": "dam-inundation",
                "dam_failure": "dam-inundation",
            }.get(hazard_id, ""))
        # A returned address check remains map-relevant even when it is a
        # non-match. Relevance means "this layer informed the summary," not
        # "the address is inside the layer."
        for evidence in hazard.get("normalized_mapped_evidence") or []:
            dataset_id = str(evidence.get("dataset_id") or "").lower()
            if "fema" in dataset_id:
                summary_map_layers.append("flood")
            elif "calfire" in dataset_id or "cal_fire" in dataset_id:
                summary_map_layers.append("wildfire")
            elif "fault" in dataset_id and evidence.get("status") != "data_unavailable":
                summary_map_layers.append("earthquake")
        for evidence in hazard.get("additional_geospatial_evidence") or []:
            if evidence.get("matched") is True and evidence.get("map_layer_key"):
                summary_map_layers.append(f"cgs-{evidence['map_layer_key']}")
    update_resident_state({
        "summary_map_layers": [item for item in dict.fromkeys(summary_map_layers) if item],
    })
    plan_hazards = all_structured_hazards[:4]
    structured_hazards = plan_hazards[:3]
    additional_local_hazards = get_additional_local_hazards(location_context, plan_hazards)
    resident_plan = build_resident_plan(
        location_context,
        all_structured_hazards,
        additional_local_hazards,
        session_data={
            "household": resident_state.get("household"),
            "preparedness": resident_state.get("preparedness"),
            "household_tags": resident_state.get("household_tags", []),
        },
    )

    try:
        data = get_zip_risk_row_for_context(location_context)
        if data:
            hazards = [
                ("Earthquake", data.get("Earthquake_Risk_Score", 0), data.get("Earthquake_Risk_Explanation", "")),
                ("Flood", data.get("Flood_Risk_Score", 0), data.get("Flood_Risk_Explanation", "")),
                ("Wildfire", data.get("Wildfire_Risk_Score", 0), data.get("Wildfire_Risk_Explanation", ""))
            ]
            hazards_sorted = sorted(hazards, key=lambda x: -float(x[1]))
            highest_hazard_name, highest_hazard_score, highest_hazard_explanation = hazards_sorted[0]
            highest_risk_level = get_risk_level(float(highest_hazard_score))
            recommended_actions = {
                "hazard_name": highest_hazard_name,
                "risk_level": highest_risk_level,
                "score": float(highest_hazard_score),
                "explanation": highest_hazard_explanation,
                "steps": get_action_steps(highest_hazard_name, highest_risk_level),
            }
            if structured_hazards:
                primary_structured = structured_hazards[0]
                recommended_actions = {
                    "hazard_name": primary_structured.get("name", primary_structured.get("label", highest_hazard_name)),
                    "risk_level": primary_structured.get("exposure_level", highest_risk_level).title(),
                    "score": primary_structured.get("structured_result", {}).get("legacy_score") or float(highest_hazard_score),
                    "explanation": primary_structured.get("why_shown", highest_hazard_explanation),
                    "steps": [
                        {
                            **item,
                            "id": item.get("action_id"),
                            "label": item.get("instruction"),
                        }
                        for item in primary_structured.get("recommended_actions", [])
                    ] or get_action_steps(highest_hazard_name, highest_risk_level),
                }
        elif location_context.get("location_mode") == "zip":
            hazards_sorted = get_default_hazards()
            recommended_actions = get_default_recommended_actions()
            warning_message = RISK_DATA_WARNING
        else:
            hazards_sorted = get_default_hazards()
            recommended_actions = get_default_recommended_actions()
    except Exception:
        logger.warning("ZIP risk context was unavailable in the summary.")
        hazards_sorted = get_default_hazards()
        recommended_actions = get_default_recommended_actions()
        warning_message = RISK_DATA_WARNING

    start_here_steps = recommended_actions["steps"][:4]
    all_checklist_items = get_action_items(
        list(dict.fromkeys(GENERAL_CHECKLIST_IDS + [item["id"] for item in recommended_actions["steps"]]))
    )
    start_here_ids = {item["id"] for item in start_here_steps}
    checklist_items = [item for item in all_checklist_items if item["id"] not in start_here_ids]

    return safe_render(
        "risk_summary.html",
        empty_state=False,
        is_example_location=resident_state.get("is_example_location", False),
        zip_code=zip_code,
        location_context=location_context,
        structured_hazards=structured_hazards,
        resident_plan=resident_plan,
        additional_local_hazards=additional_local_hazards,
        hazards=hazards_sorted,
        recommended_actions=recommended_actions,
        start_here_steps=start_here_steps,
        checklist_items=checklist_items,
        checklist_total_count=len(all_checklist_items),
        warning_message=warning_message,
        oakland_hazard_ready=is_oakland_hazard_context(zip_code, resident_state.get("address")),
        prevent_indexing=True,
    )

# --- Unified Hazard Map ---
@app.route("/map", methods=["GET", "POST"])
def map():
    """Unified hazard map showing all risks with toggleable layers"""
    resident_state = get_resident_state()
    g.contains_resident_location = bool(
        resident_state.get("zip_code")
        or resident_state.get("address")
        or resident_state.get("lat") is not None
        or resident_state.get("lon") is not None
    )
    zip_code = resident_state.get("zip_code", "94601")
    address = resident_state.get("address")
    location_context = get_session_location_context()
    location_context["zip_risk_snapshot"] = get_zip_risk_snapshot_for_context(location_context)
    requested_hazard = slugify_hazard_name(request.args.get("hazard", ""))
    if requested_hazard not in {
        "earthquake", "flood", "wildfire", "landslide", "tsunami-seiche",
        "tsunami", "dam-failure",
    }:
        requested_hazard = ""
    summary_map_layers = resident_state.get("summary_map_layers") or []
    # Map overlays are loaded independently on demand. Do not run address-level
    # hazard checks here; the FEMA snapshot is intentionally excluded from map
    # page request handling because its raw parse can exhaust small instances.
    map_hazards = []
    cgs_map_evidence = []
    map_notice = (
        "Your saved location is temporarily unavailable. Showing the example map area."
        if getattr(g, "state_unavailable", False) else None
    )
    try:
        registry = get_default_registry()
        for layer_key, layer in CGS_MAP_LAYERS.items():
            dataset = registry.get(layer["dataset_id"])
            if dataset:
                cgs_map_evidence.append({
                    "map_layer_key": layer_key,
                    "matched": f"cgs-{layer_key}" in summary_map_layers,
                    "dataset_name": dataset.dataset_name,
                    "source_url": dataset.authoritative_landing_url,
                })
    except DatasetRegistryError:
        map_notice = "Official map sources are temporarily unavailable."

    if request.method == "POST":
        return jsonify({
            "ok": True,
            "message": "The interactive assistant is disabled. Use the cited risk summary and official-source map context."
        })

    try:
        lat = resident_state.get("lat")
        lon = resident_state.get("lon")
        if not is_valid_coordinate(lat, lon):
            lat, lon = DEFAULT_LAT, DEFAULT_LON

        data = get_zip_risk_row_for_context(location_context)
        risk_scores = {
            'wildfire': {
                'score': float(data.get("Wildfire_Risk_Score", 0) or 0),
                'explanation': data.get("Wildfire_Risk_Explanation", RISK_DATA_WARNING)
            },
            'earthquake': {
                'score': float(data.get("Earthquake_Risk_Score", 0) or 0),
                'explanation': data.get("Earthquake_Risk_Explanation", RISK_DATA_WARNING)
            },
            'flood': {
                'score': float(data.get("Flood_Risk_Score", 0) or 0),
                'explanation': data.get("Flood_Risk_Explanation", RISK_DATA_WARNING)
            }
        }
        if not data and location_context.get("location_mode") == "zip":
            map_notice = RISK_DATA_WARNING
    except Exception:
        logger.warning("ZIP risk context was unavailable in the map.")
        lat, lon = DEFAULT_LAT, DEFAULT_LON
        risk_scores = {
            'wildfire': {'score': 0.0, 'explanation': RISK_DATA_WARNING},
            'earthquake': {'score': 0.0, 'explanation': RISK_DATA_WARNING},
            'flood': {'score': 0.0, 'explanation': RISK_DATA_WARNING}
        }
        map_notice = "Map data temporarily unavailable. No map-based exposure determination was completed."

    return safe_render(
        "map.html",
        zip_code=zip_code,
        risk_scores=risk_scores,
        user_lat=lat,
        user_lon=lon,
        user_address=address or f"ZIP {zip_code}",
        has_saved_location=g.contains_resident_location,
        map_notice=map_notice,
        has_precise_location=location_context.get("has_precise_location", False),
        location_mode=location_context.get("location_mode", "zip"),
        location_context=location_context,
        structured_hazards=map_hazards,
        cgs_map_evidence=cgs_map_evidence,
        cgs_map_layers=CGS_MAP_LAYERS,
        dam_inundation_map_layer=DAM_INUNDATION_MAP_LAYER,
        requested_hazard=requested_hazard,
        summary_map_layers=summary_map_layers,
        oakland_hazard_ready=is_oakland_hazard_context(zip_code, address),
        prevent_indexing=g.contains_resident_location,
    )
# ---  Page ---
@app.route("/about")
def about():
    return safe_render("about.html")


@app.route("/privacy")
def privacy_basics():
    return safe_render("privacy.html")


@app.route("/terms")
def terms():
    return safe_render("terms.html")


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(
        os.path.join(BASE_DIR, "static"),
        "favicon.ico",
        mimetype="image/vnd.microsoft.icon",
    )


@app.route('/sitemap.xml')
def sitemap():
    return send_from_directory(BASE_DIR, 'sitemap.xml')


@app.route("/robots.txt")
def robots():
    if not PUBLIC_INDEXING_ENABLED:
        return app.response_class(
            "User-agent: *\nDisallow: /\n",
            mimetype="text/plain",
        )
    return send_from_directory(BASE_DIR, "robots.txt")


# --- Resources Page ---
@app.route("/resources")
def resources():
    return safe_render("resources.html")


@app.route("/sources")
def sources():
    context = source_page_payload()
    try:
        context["mapped_dataset_registry"] = [
            item.model_dump(mode="json") for item in get_default_registry().all()
        ]
    except DatasetRegistryError:
        context["mapped_dataset_registry"] = []
    return safe_render("sources.html", **context)

# --- API Endpoints ---


@app.route("/api/health")
def api_health():
    submission_status = get_submission_config_status()
    return jsonify({
        "ok": True,
        "app": "StayReady",
        "hazard_engine": "structured",
        "required_gis_slice": "flood_address_point",
        "source_count": len(source_records_payload()),
        "local_plan_count": len(load_local_plans()),
        "resident_guidance_count": len(load_resident_guidance_chunks()),
        "ephemeral_state_backend": store_backend_name(RESIDENT_STATE_CACHE),
        "submission_backend": {
            "configured": submission_status["configured"],
            "credential_type": submission_status["credential_type"],
        },
    })


@app.route("/api/ready")
def api_ready():
    checks = {
        "ephemeral_state": store_is_ready(RESIDENT_STATE_CACHE),
        "shared_state": (
            store_backend_name(RESIDENT_STATE_CACHE) == "redis"
            if shared_state_is_required()
            else True
        ),
        "source_registry": False,
        "required_local_artifacts": False,
    }
    try:
        datasets = get_default_registry().all()
        checks["source_registry"] = bool(datasets)
        paths = REQUIRED_LOCAL_ARTIFACTS + tuple(
            item.local_path for item in datasets if item.local_path
        )
        checks["required_local_artifacts"] = all(
            path.is_file() and path.stat().st_size > 0
            for path in (Path(BASE_DIR) / name for name in paths)
        ) and bool(zip_risk_data)
    except (DatasetRegistryError, OSError):
        logger.warning("Readiness could not read the dataset registry or local artifacts.")
    ready = all(checks.values())
    return jsonify({"ready": ready, "checks": checks}), 200 if ready else 503


@app.post("/api/csp-report")
@csrf.exempt
def csp_report():
    # Reports are intentionally not persisted because page URLs may contain
    # unexpected data. Aggregate reporting can be added through an allowlist.
    return "", 204


@app.route("/api/supabase-health")
def api_supabase_health():
    return jsonify(get_supabase_health())


@app.route("/api/sources")
def api_sources():
    try:
        mapped_datasets = [
            item.model_dump(mode="json") for item in get_default_registry().all()
        ]
    except DatasetRegistryError:
        mapped_datasets = []
    return jsonify({
        "sources": source_records_payload(),
        "mapped_datasets": mapped_datasets,
        "hazards": load_hazard_registry(),
        "jurisdictions": load_jurisdictions(),
        "local_plans": load_local_plans(),
        "resident_guidance_count": len(load_resident_guidance_chunks()),
    })


@app.route("/api/local-plans")
def api_local_plans():
    return jsonify({
        "plans": load_local_plans(),
        "count": len(load_local_plans()),
        "review_note": "City-specific hazard claims are published only after a named external reviewer approves the claim.",
    })


@app.route("/api/hazards")
def api_hazards():
    location_context = get_session_location_context()
    location_context["zip_risk_snapshot"] = get_zip_risk_snapshot_for_context(location_context)
    hazards = get_all_hazards(get_saved_hazard_profile(), location_context)
    return jsonify({
        "location": location_context.get("location_result"),
        "hazards": [hazard.get("structured_result", hazard) for hazard in hazards],
        "additional_local_hazards": get_additional_local_hazards(location_context, hazards),
    })


@app.route("/api/hazards/<name>")
def api_hazard(name):
    if slugify_hazard_name(name) not in ALLOWED_HAZARD_SLUGS:
        return jsonify({"error": "Hazard not found"}), 404
    location_context = get_session_location_context()
    location_context["zip_risk_snapshot"] = get_zip_risk_snapshot_for_context(location_context)
    hazard = get_hazard_by_name(name, get_saved_hazard_profile(), location_context)
    if not hazard:
        return jsonify({"error": "Hazard not found"}), 404
    return jsonify(hazard.get("structured_result", hazard))


@app.route("/api/top-risks")
def api_top_risks():
    location_context = get_session_location_context()
    location_context["zip_risk_snapshot"] = get_zip_risk_snapshot_for_context(location_context)
    hazards = get_top_hazards_sorted_by_priority(get_saved_hazard_profile(), location_context)
    return jsonify({
        "location": location_context.get("location_result"),
        "hazards": [hazard.get("structured_result", hazard) for hazard in hazards],
        "additional_local_hazards": get_additional_local_hazards(location_context, hazards),
    })


@app.route("/api/explain-hazard", methods=["POST"])
def api_explain_hazard():
    payload = request.get_json(silent=True)
    hazard_name = (payload.get("hazard_type") or payload.get("hazard")) if isinstance(payload, dict) else None
    if not isinstance(hazard_name, str) or not hazard_name.strip():
        return jsonify({"error": "hazard_type is required"}), 400
    hazard_name = hazard_name.strip().lower()
    if len(hazard_name) > 60 or slugify_hazard_name(hazard_name) not in ALLOWED_HAZARD_SLUGS:
        return jsonify({"error": "Hazard not found"}), 404

    location_context = get_session_location_context()
    location_context["zip_risk_snapshot"] = get_zip_risk_snapshot_for_context(location_context)
    hazard = get_hazard_by_name(hazard_name, get_saved_hazard_profile(), location_context)
    if not hazard:
        return jsonify({"error": "Hazard not found"}), 404

    result = hazard.get("structured_result", {})
    chunks = retrieve_chunks(
        result.get("hazard_type", hazard_name),
        jurisdiction=location_context.get("county") or "Alameda County",
        scope=result.get("scope", ""),
    )
    return jsonify({
        "hazard": result,
        "explanation": {
            "plain_english_explanation": result.get("why_shown", ""),
            "why_shown": result.get("why_shown", ""),
            "recommended_actions": result.get("recommended_actions", []),
            "recovery_questions": result.get("recovery_questions", []),
            "limitations": result.get("limitations", []),
            "citations": result.get("sources", []),
            "confidence": result.get("confidence", "needs_review"),
            "review_status": result.get("review_status", "draft"),
        },
        "supporting_chunks": [chunk.model_dump() for chunk in chunks],
        "decision_note": "Explanation only. This endpoint does not change hazard scope, basis, GIS status, or exposure level.",
    })

# Live Earthquake API
@app.route("/api/live-earthquakes")
@rate_limit(20, 60)
def api_live_earthquakes():
    """API endpoint for recent earthquake data with normal empty states."""
    scope = request.args.get("scope", "bay_area").strip().lower()
    days = request.args.get("days", "7").strip()
    if scope not in {"bay_area", "alameda"} or days not in {"1", "7"}:
        return jsonify({"error": "Invalid earthquake query parameters."}), 400
    feed = "all_week" if days == "7" else "all_day"
    url = f"https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/{feed}.geojson"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
    except Exception:
        logger.exception("Unable to load live earthquake data.")
        return jsonify({
            "type": "FeatureCollection",
            "features": [],
            "source": "USGS Earthquake Hazards Program",
            "feature_count": 0,
            "filtered": True,
            "data_status": "unavailable",
            "message": "Recent earthquake feed is temporarily unavailable. You can still use the preparedness guidance below."
        })

    bounds_by_scope = {
        "alameda": {"min_lat": 37.4, "max_lat": 37.9, "min_lon": -122.4, "max_lon": -121.4},
        "bay_area": {"min_lat": 36.7, "max_lat": 38.7, "min_lon": -123.4, "max_lon": -120.8},
    }
    bounds = bounds_by_scope.get(scope, bounds_by_scope["bay_area"])
    
    features = []
    for feature in data.get("features", []):
        try:
            coords = feature["geometry"]["coordinates"]
            lon, lat = coords[0], coords[1]
            if (bounds["min_lat"] <= lat <= bounds["max_lat"] and
                bounds["min_lon"] <= lon <= bounds["max_lon"]):
                props = feature["properties"]
                props["depth"] = coords[2] if len(coords) > 2 else 0
                features.append(feature)
        except Exception:
            logger.exception("Skipping malformed earthquake feature.")

    message = (
        f"No recent earthquakes found in the selected {scope.replace('_', ' ')} window."
        if not features else
        f"Showing {len(features)} recent earthquakes from the USGS {feed.replace('_', ' ')} feed."
    )
    return jsonify({
        "type": "FeatureCollection",
        "features": features,
        "source": "USGS Earthquake Hazards Program",
        "feature_count": len(features),
        "filtered": True,
        "data_status": "no_recent_events" if not features else "checked",
        "message": message,
        "scope": scope,
        "days": 7 if feed == "all_week" else 1,
    })

# Wildfire zones API
@app.route("/api/wildfire-zones")
@rate_limit(20, 60)
def api_wildfire_zones():
    """Serve a preprocessed wildfire ZIP slice without parsing the raw layer."""
    resident_state = get_resident_state()
    zip_code = request.args.get("zip") or resident_state.get("zip_code")
    lat = request.args.get("lat") or resident_state.get("lat")
    lon = request.args.get("lon") or resident_state.get("lon")
    if zip_code and not valid_zip(zip_code):
        return jsonify({"error": "Invalid ZIP code."}), 400
    coordinates = (
        valid_coordinate_pair(lat, lon, COVERAGE_BOUNDS)
        if lat is not None or lon is not None
        else None
    )
    if (lat is not None or lon is not None) and coordinates is None:
        return jsonify({"error": "Invalid map coordinates."}), 400
    source = "CAL FIRE effective SRA zones and 2025 LRA recommendations"
    decision, blocked = map_dataset_publication_gate(
        "calfire_fhsz_local",
        source,
        filtered=bool(zip_code or coordinates),
    )
    if blocked is not None:
        return jsonify(blocked)

    if not zip_code and coordinates:
        zip_code = get_zip_from_coordinates(*coordinates)
    if not zip_code or not valid_zip(zip_code):
        return jsonify({"error": "A valid Alameda County ZIP or location is required."}), 400

    processed_path = (
        Path(BASE_DIR) / "static" / "processed" / "wildfire_by_zip"
        / f"{zip_code}.geojson"
    )
    unavailable = {
        "type": "FeatureCollection",
        "features": [],
        "source": source,
        "source_url": decision["source_url"],
        "dataset_id": decision["dataset_id"],
        "dataset_version": decision["dataset_version"],
        "dataset_review_status": decision["dataset_review_status"],
        "feature_count": 0,
        "filtered": True,
        "data_status": "data_unavailable",
        "map_data_status": "data_unavailable",
        "address_match_status": "not_checked",
        "publication_status": decision["publication_status"],
        "message": (
            "The CAL FIRE visual overlay is temporarily unavailable. "
            "This does not establish low hazard or safety."
        ),
    }
    try:
        if not processed_path.is_file():
            return jsonify(unavailable)
        if processed_path.stat().st_size > MAX_WILDFIRE_SLICE_BYTES:
            logger.warning("Wildfire ZIP slice exceeds the safe file limit.")
            return jsonify(unavailable)
        with processed_path.open("r", encoding="utf-8") as source_file:
            data = json.load(source_file)
        if not usable_geojson_layer(data):
            return jsonify(unavailable)

        filter_bounds = None
        if coordinates:
            filter_bounds = build_filter_bounds(
                lat=coordinates[0],
                lon=coordinates[1],
                prefer_point=True,
            )
        filtered = filter_geojson_by_bounds(
            data,
            filter_bounds,
            simplify=False,
        )
        filtered.update({
            "source": source,
            "source_url": decision["source_url"],
            "dataset_id": decision["dataset_id"],
            "dataset_version": decision["dataset_version"],
            "dataset_review_status": decision["dataset_review_status"],
            "publication_status": decision["publication_status"],
            "feature_count": len(filtered.get("features", [])),
            "filtered": True,
            "data_status": "checked",
            "map_data_status": "checked",
            "address_match_status": "not_checked",
            "message": (
                f"Showing simplified CAL FIRE display polygons for ZIP {zip_code}. "
                "SRA zones and 2025 LRA recommendations remain distinct; this "
                "display is not address evidence or a safety determination."
            ),
        })
        encoded = json.dumps(filtered, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_WILDFIRE_MAP_RESPONSE_BYTES:
            logger.warning(
                "Wildfire response exceeds safe limit bytes=%s",
                len(encoded),
            )
            return jsonify(unavailable)
        return app.response_class(encoded, mimetype="application/json")
    except (OSError, UnicodeError, json.JSONDecodeError):
        logger.warning("Unable to serve a processed wildfire slice.")
        return jsonify(unavailable)

# Flood zones API
@app.route("/api/flood-zones")
@rate_limit(20, 60)
def api_flood_zones():
    """Serve a preprocessed ZIP slice without parsing the raw FEMA dataset."""
    resident_state = get_resident_state()
    zip_code = request.args.get("zip") or resident_state.get("zip_code")
    if not zip_code or not valid_zip(zip_code):
        return jsonify({"error": "Invalid ZIP code."}), 400
    decision, blocked = map_dataset_publication_gate(
        "fema_nfhl_local", "FEMA National Flood Hazard Layer", filtered=True,
    )
    if blocked is not None:
        return jsonify(blocked)

    processed_path = (
        Path(BASE_DIR) / "static" / "processed" / "flood_by_zip"
        / f"{zip_code}.geojson"
    )
    unavailable = {
        "type": "FeatureCollection",
        "features": [],
        "source": "FEMA National Flood Hazard Layer",
        "feature_count": 0,
        "filtered": True,
        "data_status": "data_unavailable",
        "map_data_status": "data_unavailable",
        "address_match_status": "not_checked",
        "message": (
            "FEMA flood visual overlay is temporarily unavailable. "
            "The map is still usable."
        ),
    }
    try:
        if not processed_path.is_file():
            return jsonify(unavailable)
        if processed_path.stat().st_size > 4_000_000:
            logger.warning("Flood ZIP slice exceeds the safe file limit.")
            return jsonify(unavailable)
        with processed_path.open("r", encoding="utf-8") as source:
            data = json.load(source)
        if not usable_geojson_layer(data):
            return jsonify(unavailable)

        features = data.get("features", [])
        payload = {
            "type": "FeatureCollection",
            "features": features,
            "source": "FEMA National Flood Hazard Layer",
            "feature_count": len(features),
            "filtered": True,
            "data_status": "checked",
            "map_data_status": "checked",
            "address_match_status": "not_checked",
            "source_url": decision["source_url"],
            "dataset_id": decision["dataset_id"],
            "dataset_version": decision["dataset_version"],
            "dataset_review_status": decision["dataset_review_status"],
            "publication_status": decision["publication_status"],
            "message": (
                f"Showing {len(features)} simplified FEMA polygons for ZIP {zip_code}. "
                "This display does not determine property safety."
            ),
        }
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if len(encoded) > 2_500_000:
            logger.warning(
                "Flood response exceeds safe limit bytes=%s",
                len(encoded),
            )
            return jsonify(unavailable)
        return app.response_class(encoded, mimetype="application/json")
    except (OSError, UnicodeError, json.JSONDecodeError):
        logger.warning("Unable to serve a processed FEMA flood slice.")
        return jsonify(unavailable)

# Fault lines API
@app.route("/api/fault-lines")
@rate_limit(20, 60)
def api_fault_lines():
    """API endpoint for earthquake fault lines"""
    source = "USGS and contributing California Geological Survey fault records"
    decision, blocked = map_dataset_publication_gate(
        "usgs_cgs_faults_local",
        source,
        filtered=False,
    )
    if blocked is not None:
        return jsonify(blocked)
    data = load_geojson_file("Fault_lines.Geojson")
    if not usable_geojson_layer(data):
        return jsonify({
            "type": "FeatureCollection",
            "features": [],
            "source": source,
            "feature_count": 0,
            "filtered": False,
            "data_status": "data_unavailable",
            "map_data_status": "data_unavailable",
            "address_match_status": "not_checked",
            "publication_status": decision["publication_status"],
            "message": "Official layer unavailable — not checked.",
        })
    payload = {
        **data,
        "source": source,
        "source_url": decision["source_url"],
        "dataset_id": decision["dataset_id"],
        "dataset_version": decision["dataset_version"],
        "dataset_review_status": decision["dataset_review_status"],
        "publication_status": decision["publication_status"],
        "feature_count": len(data.get("features", [])),
        "filtered": False,
        "data_status": "checked",
        "message": (
            "Showing loaded mapped fault traces as proximity context, not as "
            "fault-zone membership or a property safety determination."
        ),
    }
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_FAULT_MAP_RESPONSE_BYTES:
        logger.warning("Fault response exceeds safe limit bytes=%s", len(encoded))
        return jsonify({
            "type": "FeatureCollection",
            "features": [],
            "source": source,
            "feature_count": 0,
            "filtered": False,
            "data_status": "data_unavailable",
            "map_data_status": "data_unavailable",
            "address_match_status": "not_checked",
            "publication_status": decision["publication_status"],
            "message": (
                "The fault-line display exceeded the safe response limit and was "
                "not shown. This does not establish low hazard or safety."
            ),
        })
    return app.response_class(encoded, mimetype="application/json")


@app.route("/api/cgs-map-layer/<layer_key>")
@rate_limit(20, 60)
def api_cgs_map_layer(layer_key):
    if layer_key not in ALLOWED_CGS_LAYER_KEYS:
        return jsonify({
            "type": "FeatureCollection",
            "features": [],
            "data_status": "data_unavailable",
            "message": "Official CGS map layer unavailable — not displayed.",
        }), 404
    layer = CGS_MAP_LAYERS.get(layer_key)
    if not layer:
        return jsonify({
            "type": "FeatureCollection",
            "features": [],
            "data_status": "data_unavailable",
            "message": "Official CGS map layer unavailable — not displayed.",
        }), 404

    decision, blocked = map_dataset_publication_gate(
        layer["dataset_id"], "California Geological Survey", filtered=True,
    )
    if blocked is not None:
        return jsonify(blocked)
    try:
        point = (
            (request.args.get("lat"), request.args.get("lon"))
            if "lat" in request.args or "lon" in request.args else remote_overlay_point()
        )
        coordinates = valid_coordinate_pair(*point, COVERAGE_BOUNDS)
        if not coordinates:
            raise ValueError("Coordinates are unavailable.")
        lat, lon = coordinates
        service = GeospatialEvidenceService(project_root=BASE_DIR)
        payload = service.map_geojson(
            layer["dataset_id"],
            lat=lat,
            lon=lon,
        )
        dataset = get_default_registry().get(layer["dataset_id"])
        if dataset is None:
            raise DatasetRegistryError("CGS dataset is not registered.")
        payload.update({
            "source": "California Geological Survey",
            "source_url": dataset.authoritative_landing_url,
            "source_summary": dataset.source_summary or dataset.intended_claim,
            "limitations": dataset.prohibited_claims,
            "public_claim_status": "official_verified" if decision["dataset_review_status"] == "verified" else "official_provisional",
            "publication_status": decision["publication_status"],
            "feature_count": len(payload.get("features", [])),
            "available_feature_count": payload.get("available_feature_count", len(payload.get("features", []))),
            "partial": bool(payload.get("partial")),
            "filtered": True,
            "data_status": "partial" if payload.get("partial") else "checked",
            "message": (
                (
                    f"Showing {len(payload.get('features', []))} simplified nearby polygons from the official CGS map service. "
                    "The display is limited for performance; address-point checks use the full service."
                    if payload.get("partial") else
                    f"Showing {len(payload.get('features', []))} simplified nearby polygons from the official CGS map service."
                )
                if payload.get("features") else
                "No CGS polygons were returned for this map window. This is not a safety determination."
            ),
        })
        return jsonify(payload)
    except (DatasetRegistryError, TypeError, ValueError, requests.RequestException):
        return jsonify({
            "type": "FeatureCollection",
            "features": [],
            "source": "California Geological Survey",
            "feature_count": 0,
            "filtered": True,
            "data_status": "data_unavailable",
            "message": "Official CGS map layer unavailable — not displayed.",
        })


@app.route("/api/dam-inundation-layer")
@rate_limit(20, 60)
def api_dam_inundation_layer():
    decision, blocked = map_dataset_publication_gate(
        DAM_INUNDATION_DATASET_ID, DAM_INUNDATION_SOURCE_AGENCY, filtered=True,
    )
    if blocked is not None:
        return jsonify(blocked)
    unavailable = {
        "type": "FeatureCollection",
        "features": [],
        "source": DAM_INUNDATION_SOURCE_AGENCY,
        "feature_count": 0,
        "filtered": True,
        "data_status": "data_unavailable",
        "limitations": [
            "The official DWR/DSOD map service was unavailable, so no boundary is displayed.",
            "Missing map data does not establish low risk or safety.",
            "Actual evacuation instructions come from local emergency officials.",
        ],
        "message": "Official DWR/DSOD dam inundation layer unavailable — not displayed.",
    }
    try:
        coordinates = valid_coordinate_pair(*remote_overlay_point(), COVERAGE_BOUNDS)
        if not coordinates:
            raise ValueError("Coordinates are unavailable.")
        lat, lon = coordinates
        service = GeospatialEvidenceService(project_root=BASE_DIR)
        payload = service.map_geojson(
            DAM_INUNDATION_DATASET_ID,
            lat=lat,
            lon=lon,
            radius_degrees=0.04,
        )
        dataset = get_default_registry().get(DAM_INUNDATION_DATASET_ID)
        if dataset is None:
            raise DatasetRegistryError("DWR/DSOD dataset is not registered.")
        feature_count = len(payload.get("features", []))
        partial = bool(payload.get("partial"))
        payload.update({
            "source": DAM_INUNDATION_SOURCE_AGENCY,
            "source_url": dataset.authoritative_landing_url,
            "service_url": dataset.exact_service_or_download_url,
            "source_summary": dataset.source_summary or dataset.intended_claim,
            "limitations": dataset.prohibited_claims,
            "public_claim_status": "official_verified" if decision["dataset_review_status"] == "verified" else "official_provisional",
            "publication_status": decision["publication_status"],
            "feature_count": feature_count,
            "available_feature_count": payload.get("available_feature_count", feature_count),
            "partial": partial,
            "filtered": True,
            "data_status": "partial" if partial else "checked",
            "message": (
                (
                    f"Showing {feature_count} simplified nearby hypothetical dam-failure inundation boundaries. "
                    "The display is limited for performance; address-point checks use the full official service."
                    if partial else
                    f"Showing {feature_count} nearby hypothetical dam-failure inundation boundaries from DWR/DSOD."
                )
                if feature_count else
                "No DWR/DSOD dam-failure inundation polygons were returned for this map window. This is not a safety determination."
            ),
        })
        return jsonify(payload)
    except (DatasetRegistryError, TypeError, ValueError, requests.RequestException):
        return jsonify(unavailable)

# ZIP boundary API
@app.route("/api/zip-boundary/<zip_code>")
def api_zip_boundary(zip_code):
    """API endpoint for ZIP code boundary"""
    if not valid_zip(zip_code):
        return jsonify({"error": "Invalid ZIP code."}), 400
    boundary_data = get_zip_boundary(zip_code)
    if boundary_data:
        return jsonify(boundary_data)
    return jsonify({
        "type": "FeatureCollection",
        "features": [],
        "message": "ZIP boundary data is temporarily unavailable. No ZIP-boundary determination was completed."
    })

# County boundary API
@app.route("/api/county-boundary")
def api_county_boundary():
    """API endpoint for Alameda County boundary"""
    data = load_geojson_file("countbound.geojson")
    if data:
        return jsonify(data)
    return jsonify({
        "type": "FeatureCollection",
        "features": [],
        "message": "Map data temporarily unavailable. You can still view your risk and preparedness steps below."
    })

# Risk assessment API
@app.route("/api/risk-assessment/<zip_code>")
def api_risk_assessment(zip_code):
    """Compatibility endpoint exposing non-authoritative ZIP fallback rankings."""
    if not valid_zip(zip_code):
        return jsonify({"error": "Invalid ZIP code."}), 400
    data = zip_risk_data.get(zip_code)
    if not data:
        return jsonify({
            "zip_code": zip_code,
            "result_type": "legacy_zip_fallback",
            "risks": {
                "wildfire": {"ranking_score": 0, "priority_band": "Unknown", "explanation": RISK_DATA_WARNING},
                "earthquake": {"ranking_score": 0, "priority_band": "Unknown", "explanation": RISK_DATA_WARNING},
                "flood": {"ranking_score": 0, "priority_band": "Unknown", "explanation": RISK_DATA_WARNING}
            },
            "highest_fallback_ranking_score": 0,
            "limitation": ZIP_FALLBACK_LIMITATION,
            "message": RISK_DATA_WARNING
        })
    try:
        assessment = {
            "zip_code": zip_code,
            "result_type": "legacy_zip_fallback",
            "limitation": ZIP_FALLBACK_LIMITATION,
            "risks": {
                "wildfire": {
                    "ranking_score": float(data.get("Wildfire_Risk_Score", 0)),
                    "priority_band": get_fallback_priority_band(float(data.get("Wildfire_Risk_Score", 0))),
                    "explanation": data.get("Wildfire_Risk_Explanation", ""),
                    "mapped_category": data.get("Wildfire_Hazard_Level", "Unknown")
                },
                "earthquake": {
                    "ranking_score": float(data.get("Earthquake_Risk_Score", 0)),
                    "priority_band": get_fallback_priority_band(float(data.get("Earthquake_Risk_Score", 0))),
                    "explanation": data.get("Earthquake_Risk_Explanation", "")
                },
                "flood": {
                    "ranking_score": float(data.get("Flood_Risk_Score", 0)),
                    "priority_band": get_fallback_priority_band(float(data.get("Flood_Risk_Score", 0))),
                    "explanation": data.get("Flood_Risk_Explanation", ""),
                    "mapped_category": data.get("Flood_Control_District", "Unknown")
                }
            },
            "highest_fallback_ranking_score": max(
                float(data.get("Wildfire_Risk_Score", 0)),
                float(data.get("Earthquake_Risk_Score", 0)),
                float(data.get("Flood_Risk_Score", 0))
            )
        }
        return jsonify(assessment)
    except Exception:
        logger.warning("Legacy ZIP risk assessment failed.")
        return jsonify({
            "zip_code": zip_code,
            "result_type": "legacy_zip_fallback",
            "risks": {
                "wildfire": {"ranking_score": 0, "priority_band": "Unknown", "explanation": RISK_DATA_WARNING},
                "earthquake": {"ranking_score": 0, "priority_band": "Unknown", "explanation": RISK_DATA_WARNING},
                "flood": {"ranking_score": 0, "priority_band": "Unknown", "explanation": RISK_DATA_WARNING}
            },
            "highest_fallback_ranking_score": 0,
            "limitation": ZIP_FALLBACK_LIMITATION,
            "message": RISK_DATA_WARNING
        })

# --- Hazard Routes ---
@app.route("/wildfire", methods=["GET", "POST"])
def wildfire():
    return redirect(url_for("hazard_detail", name="wildfire"))

@app.route("/flood", methods=["GET", "POST"])
def flood():
    return redirect(url_for("hazard_detail", name="flood"))

@app.route("/earthquake", methods=["GET", "POST"])
def earthquake():
    return redirect(url_for("hazard_detail", name="earthquake"))

# --- Live Earthquake Map ---
@app.route("/live-earthquake-map")
def live_earthquake_map():
    saved_zip = get_resident_state().get("zip_code")
    g.contains_resident_location = bool(saved_zip)
    zip_code = saved_zip or "94601"
    try:
        zip_geojson_data = get_zip_boundary(zip_code)
        zip_geojson = json.dumps(zip_geojson_data) if zip_geojson_data else "{}"
    except Exception:
        logger.warning("Live earthquake map boundary could not be loaded.")
        zip_geojson = "{}"

    return safe_render("live_earthquake_map.html", zip_geojson=zip_geojson, zip_code=zip_code)

# --- Run App ---
if __name__ == "__main__":
    app.run(debug=False)

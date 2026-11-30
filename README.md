# StayReadyNow

StayReadyNow is a privacy-first disaster-preparedness web application for
Alameda County, California. It helps a resident check available official hazard
layers for a location, understand what those findings do and do not mean, and
choose practical household actions.

**Current status:** limited, English-only preview. Safety, usability,
accessibility, dataset, and production-operations review are still in progress.
StayReadyNow is independent educational software—not an official emergency,
evacuation, engineering, insurance, or real-estate disclosure service.

- Live preview: [stayreadynow.org](https://stayreadynow.org)
- Release status: [`data/release_approvals.json`](data/release_approvals.json)
- [Staging, release and rollback checklist](docs/release-checklist.md)
- Launch criteria: [`docs/customer-ready-implementation.md`](docs/customer-ready-implementation.md)
- Security and privacy posture: [`SECURITY.md`](SECURITY.md)

## Why this project exists

Public hazard information is authoritative but fragmented across agency map
viewers, planning documents, alerts, and preparedness guides. A resident can
easily confuse a polygon match, a nearby feature, citywide planning context, or
an unavailable dataset with a complete statement about a building's safety.

StayReadyNow keeps those evidence types separate. It deliberately does not
produce a blended property-risk score or turn missing data into a reassuring
result.

## Product flow

1. Resolve an Alameda County address through county address points, with a
   credentialed geocoder as a bounded fallback.
2. Validate the result against official county geography.
3. Hold the address and coordinates in short-lived server-side state; never put
   them in result URLs, analytics, or durable application records.
4. Evaluate each approved hazard source independently.
5. Present mapped findings, proximity context, local-plan context, unavailable
   checks, limitations, and official confirmation links separately.
6. Connect the resident to practical preparedness actions and official alert or
   response services.

```mermaid
flowchart LR
    A[Resident address input] --> B[County address-point resolution]
    B --> C[Official boundary validation]
    C --> D[Opaque token and expiring server state]
    D --> E[Dataset registry publication gate]
    E --> F[Independent evidence adapters]
    F --> G[Typed findings and explicit unknowns]
    G --> H[Plain-language summary]
    H --> I[Household action and official handoffs]

    E -. provisional or unavailable .-> J[Withheld / not checked]
    J --> G
```

## Trust model

The application uses a fail-closed publication model:

- `verified` — a named human reviewer approved the exact source version.
- `provisional` — the source appears official, but lineage, edition, coverage,
  licensing, or human comparison is incomplete.
- `data_unavailable` — the check could not be completed safely.
- `invalid` or `retired` — the source cannot support a current public claim.

When `STAYREADY_REQUIRE_VERIFIED_DATASETS=1`, public evidence must be withheld
unless its exact registry version is verified. Automated tests may validate
schemas, checksums, coverage, and deterministic fixtures, but they cannot grant
human approval. See
[`docs/geospatial_dataset_verification.md`](docs/geospatial_dataset_verification.md).

## Technical architecture

- **Application:** Python, Flask, Jinja, Gunicorn
- **Geospatial:** Shapely, PyProj, Pyogrio, streamed address-evidence checks,
  and deterministic ZIP-sized display overlays
- **Map UI:** Leaflet with a coordinate-free text alternative
- **State:** Redis-compatible expiring state in hosted environments; local
  development fallback for tests and workstation use
- **Intake:** Supabase-backed feedback and organization-interest workflows when
  configured
- **Analytics:** PostHog with an explicit event/property allowlist that excludes
  addresses, coordinates, ZIP codes, household selections, and email addresses
- **Hosting:** Render blueprints for preview/staging, plus scheduled source-change
  monitoring
- **Quality:** Automated tests cover location resolution, evidence safety,
  privacy, security, accessibility contracts, performance, SEO, and release governance.

Important modules:

| Area | Entry point |
| --- | --- |
| HTTP routes and response policy | [`app.py`](app.py) |
| Address and jurisdiction resolution | [`county_location_service.py`](county_location_service.py) |
| Structured hazard evaluation | [`hazard_engine.py`](hazard_engine.py) |
| Dataset contracts and adapters | [`geospatial/`](geospatial/) |
| Dataset publication registry | [`data/geospatial/datasets.json`](data/geospatial/datasets.json) |
| Resident guidance | [`resident_guidance_engine.py`](resident_guidance_engine.py) |
| Summary view model | [`risk_summary_view_model.py`](risk_summary_view_model.py) |
| Release validator | [`scripts/validate_release.py`](scripts/validate_release.py) |
| Source-change monitor | [`scripts/source_change_report.py`](scripts/source_change_report.py) |
| Wildfire display preprocessor | [`scripts/preprocess_calfire_wildfire.py`](scripts/preprocess_calfire_wildfire.py) |

## Run locally

Requirements:

- Python 3.12 (matches CI and Render)
- A virtual environment
- Optional Redis, Supabase, and ArcGIS credentials for their related workflows

```bash
python -m venv venv
source venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example .env
python app.py
```

Open `http://127.0.0.1:5000`. County address and boundary lookups use public
services. Local development previews provisional layers and uses a temporary
filesystem cache when Redis is unset. Feedback and updates require a configured
Supabase backend. Use Oakland City Hall for a live public example.

| Environment variable | Purpose |
| --- | --- |
| `DEPLOYMENT_ENV` | `development`, `staging`, or `production`. Hosted environments require Redis and reviewed map editions. |
| `FLASK_SECRET_KEY` | Stable server-side secret shared by all workers. Use at least 32 characters for staging and production. |
| `REDIS_URL` | Optional for local development. Required in staging and production. Use the Render Key Value internal connection string. |
| `STAYREADY_REQUIRE_VERIFIED_DATASETS` | Set to `1` to simulate verified-only behavior locally. Render and deployed environments enforce this policy. |
| `ARCGIS_GEOCODING_TOKEN` | Optional server credential for bounded World Geocoding fallback. County address points work independently. |
| `SUPABASE_URL`, `SUPABASE_SECRET_KEY` | Optional project URL and backend secret for feedback, organization inquiries, and the update list. |
| `SUPABASE_ENABLED`, `SUPABASE_ANON_KEY` | Optional legacy official-data reader. Feedback and update signups use the server-side credential above. |

To exercise Redis locally, run `redis-server --bind 127.0.0.1` and set
`REDIS_URL=redis://127.0.0.1:6379/0`. Use a dedicated disposable Redis instance
for outage tests. To rebuild the FEMA and CAL FIRE display overlays, run
`python scripts/preprocess_fema_flood.py` and
`python scripts/preprocess_calfire_wildfire.py` from the repository root.
The builds use the committed local source files. Simplified ZIP overlays are
for display. Address checks use their registered evidence sources.

Never use a real residential address in screenshots, issues, test fixtures, or
portfolio demonstrations. Use a public civic location or a documented fixture.

## Frontend assets

The homepage terrain preview is a local WebP with the Alameda County outline
from `static/countbound.geojson`. It uses [Mapzen Terrain Tiles](https://registry.opendata.aws/terrain-tiles/)
and [their underlying data sources](https://github.com/tilezen/joerd/blob/master/docs/attribution.md).
The image is geographic context for the public Oakland City Hall example.
Hazard overlays use the separate verified-only policy. DM Sans and Instrument
Serif are self-hosted under the SIL Open Font License in `static/fonts/`.

## Verify changes

```bash
pytest -q
ruff check . --select E9,F63,F7,F82
pip-audit -r requirements.txt
python scripts/verify_evidence_gold_set.py --no-write
python scripts/validate_release.py
python scripts/check_location_acceptance.py --live
```

The public-beta gate is intentionally separate:

```bash
python scripts/validate_release.py --public-beta
```

It must continue to fail until real named reviewers, research owners, an
independent accessibility auditor, and an authorized production operator supply
the required evidence. Do not replace those approvals with generated names or
automated output.

## Privacy boundaries

- No resident account is required.
- The signed browser cookie contains an opaque result token, not an address.
- Exact locations and household choices are short-lived server-side state.
- Sensitive location or household fields are excluded from analytics.
- Personalized result pages must not be indexed, archived, or shared by URL.
- Official GIS and geocoding providers may still receive bounded query data and
  operate under their own logging policies.

See [`templates/privacy.html`](templates/privacy.html) for resident-facing
language and [`SECURITY.md`](SECURITY.md) for the engineering threat boundary.

## Release process

Technical correctness is necessary but not sufficient for a safety-sensitive
release. The planned public beta also requires:

- named emergency-management/GIS and English critical-journey review;
- at least eight moderated sessions across four county regions, including three
  participants with relevant access needs;
- an independent WCAG 2.2 AA audit with critical and serious findings closed;
- confirmed credentials, monitoring, rollback, and shared state; and
- an authorized staged rollout.

The deployment probe `/api/ready` reports critical state and artifact checks.
`/api/health` reports liveness and whether optional submission credentials look
valid. See the [release checklist](docs/release-checklist.md) for dashboard setup,
troubleshooting and rollback.

The canonical status record is
[`data/release_approvals.json`](data/release_approvals.json). Only real evidence
may change it.

## Scope deliberately deferred

StayReadyNow does not currently attempt to provide:

- live incident or evacuation alerts;
- engineering, insurance, legal-disclosure, or parcel determinations;
- a numeric property-risk score;
- automated AI safety advice;
- statewide coverage;
- unreviewed machine-translated critical guidance; or
- insurer, lender, tenant-screening, or property-screening workflows.

Those additions would materially change the safety, privacy, accessibility, and
legal review required by the product.

## Portfolio case-study themes

The repository demonstrates more than a map interface. Useful engineering and
product stories include:

- rejecting false precision in favor of typed evidence and explicit unknowns;
- designing short-lived exact-location state without shareable result URLs;
- isolating external-source failures so one unavailable layer never becomes a
  false all-clear;
- enforcing a distinction between automated checks and accountable human review;
- balancing local accuracy against premature geographic expansion; and
- treating accessibility and comprehension as release gates for public-safety
  software.

Outcome claims should be added only after reviewed research or partner pilots.
Do not describe StayReadyNow as approved, official, or used by a public agency
without documented authorization.

Supporting product and growth materials:

- [`docs/implementation-audit-2026-08-30.md`](docs/implementation-audit-2026-08-30.md)
- [`docs/market-and-business-analysis.md`](docs/market-and-business-analysis.md)
- [`docs/90-day-product-growth-roadmap.md`](docs/90-day-product-growth-roadmap.md)
- [`docs/partner-pilot-one-pager.md`](docs/partner-pilot-one-pager.md)
- [`docs/resident-research-session-guide.md`](docs/resident-research-session-guide.md)
- [`docs/portfolio-case-study.md`](docs/portfolio-case-study.md)
- [`docs/partner-outreach-tracker.csv`](docs/partner-outreach-tracker.csv)

## Responsible reporting

Do not submit real addresses, credentials, medical details, or exploit data in a
public issue. Follow [`SECURITY.md`](SECURITY.md) for private reporting guidance.

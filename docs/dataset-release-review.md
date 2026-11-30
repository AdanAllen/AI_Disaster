# Mapped dataset release review

November 29, 2026 · Alameda County, California

All eight mapped registry editions are provisional. Deployed builds withhold
their address evidence and map overlays pending review. ZIP and county
boundaries, preparedness guidance, approved local-plan context, and the
separate USGS recent-earthquake feed remain usable. A selected point may be
resolved successfully while associated mapped checks are unavailable.

## Source inventory

The [dataset registry](../data/geospatial/datasets.json) lists exact service URLs,
checksums, licensing and attribution notes, permitted claims, and limitations.
Local GeoJSON uses CRS84 longitude/latitude. Remote point queries submit WGS84
coordinates to the published feature service. Bounded remote map responses and
simplified ZIP slices are for display.

| Registered source | Edition, coverage and method | Decision needed |
| --- | --- | --- |
| [FEMA NFHL](https://www.fema.gov/flood-maps/national-flood-hazard-layer) | Alameda County 06001C, package dated May 25, 2026, retrieved July 27. Local point-in-polygon check uses NFHL layer 28 geometry and same-package effective-panel coverage metadata. | Compare with the current FEMA viewer, including a panel transition, Zone D, shaded/unshaded X and a Special Flood Hazard Area edge. Confirm that panel dates and the documented service/archive geometry discrepancy support the claim. |
| [CAL FIRE Fire Hazard Severity Zones](https://osfm.fire.ca.gov/what-we-do/community-wildfire-preparedness-and-mitigation/fire-hazard-severity-zones) | Local Alameda County intersection against effective SRA 23_3, 2025 LRA recommendations and 26_1 responsibility-area polygons. Retrieved July 27. | Compare boundary cases and verify municipal adoption before describing any LRA recommendation as adopted. Confirm the source category describes severity, with smoke and evacuation impacts outside that mapped claim. |
| [USGS/CGS fault traces](https://www.usgs.gov/programs/earthquake-hazards/earthquake-geology) | Local 705-feature CRS84 line snapshot. Distance supplies proximity context. Edition, retrieval date and complete lineage are unverified. | Identify the exact official snapshot, coverage and distance methodology, or replace it with a reproducible source and review the replacement edition. Proximity and regulatory fault-zone membership require separate evidence. |
| [CGS Alquist-Priolo zones](https://www.conservation.ca.gov/cgs/sh/alquist-priolo) | ArcGIS polygon intersection, native EPSG:3310, 2025 metadata, accessed June 6, 2026. Statewide source clipped to StayReady’s county use. | Review the changed schema and Oakland East label described below. Compare regulation, quadrangle boundaries and coverage in EQ Zapp before approval. |
| [CGS liquefaction zones](https://www.conservation.ca.gov/cgs/shma) | ArcGIS polygon intersection, native EPSG:3310, 2025 metadata, accessed June 6, 2026. Coverage follows evaluated map areas. | Review the changed schema and confirm shoreline match, documented non-match and unevaluated case in EQ Zapp. |
| [CGS earthquake-induced landslide zones](https://www.conservation.ca.gov/cgs/shma) | ArcGIS polygon intersection, native EPSG:3310, 2025 metadata, accessed June 6, 2026. Coverage follows evaluated map areas. | Review the changed schema, then compare hillside positive, evaluated non-match and unevaluated locations in EQ Zapp. |
| [CGS tsunami hazard areas](https://www.conservation.ca.gov/cgs/tsunami/maps) | ArcGIS polygon intersection, native EPSG:3857, accessed June 6, 2026. Coverage follows mapped shoreline and planning areas. | Compare shoreline and inland examples with the current viewer and record the applicable edition and planning-area limits. |
| [DWR/DSOD inundation scenarios](https://water.ca.gov/programs/all-programs/division-of-safety-of-dams/inundation-maps) | Published October 1, 2025 boundaries, native EPSG:3310, accessed June 15, 2026. Point intersection returns hypothetical scenarios. Some boundaries are omitted or redacted. | Review single, overlapping, and out-of-coverage scenarios. Confirm displayed scenario attributes and the distinction between planning areas and evacuation instructions. |

The USGS live feed returns recent observed events in a Bay Area view, with a
bounded time window and an explicit unavailable state. It is an observation
feed for map context. Local hazard mitigation plan findings use their own
citation, jurisdiction, edition, and publication gates. A planning-area claim
does not establish an intersection at an address.

## Live evidence that needs review

- The deterministic evidence suite returned **34 passed, zero failures and six scope-review skips**. The live official-service comparison returned **25 passed and one mismatch** on two runs.
- The live case `ap-positive-oakland-east` retained a positive polygon match. The committed comparison expected the category `Oakland East`. The live service returned a single feature with a semicolon-delimited list of quadrangle names including Oakland East. Confirm what the attribute represents against the official viewer and Oakland East map. Keep both the raw returned value and the reviewed display interpretation in the evidence record. [Oakland East official map](https://www.conservation.ca.gov/cgs/documents/publications/ezrim/OAKLAND_EAST_EZRIM_a11y.pdf)
- The live source monitor reported schema fingerprint changes for `cgs_alquist_priolo_remote`, `cgs_liquefaction_remote`, and `cgs_earthquake_landslide_remote`. The services responded. Compare old and current field names, types, metadata and coverage, confirm any adapter impact, and rerun known match, non-match and unevaluated cases. Schema fingerprints cannot establish that every feature is unchanged.
- Production returned data for the flood, wildfire and fault-trace overlay probes and returned an unavailable state for unauthenticated CGS liquefaction and DSOD overlay probes. The current Render deployment configuration was not visible. The verified-only checkout withheld these provisional overlays in local staging.

## Record a decision

1. Assign a named GIS or emergency-management reviewer for each exact dataset edition. Have the reviewer fill out the [verification checklist](geospatial_dataset_verification.md) and attach official-viewer comparisons using public test locations.
2. Reconcile each discrepancy, record the source edition, retrieval date, CRS, coverage evidence and approved claim wording, and confirm the current snapshot hash or service fingerprint. Preserve unresolved editions as provisional or document an explicit unavailable or retired decision.
3. Update `data/geospatial/datasets.json` with the reviewed edition, status, `human_reviewer` and `human_reviewed_at` only after the signed decision. Retain the evidence reference under the release record. Re-run deterministic and live checks, validate the build artifacts, and confirm the staging UI says what the dataset actually supports.
4. Record the independent mapped-methodology decision in `data/release_approvals.json`. Keep the verified-only policy active during the staged release.

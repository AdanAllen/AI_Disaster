# StayReady address-risk methodology gap

## December 2026 implementation and research

The report opens with returned address findings. It shows fault-zone intersections alongside the name and distance of the nearest mapped fault trace. It also shows FEMA zone designations, adopted wildfire overlays, and named dam inundation scenarios. Agency viewers are available under Sources and map checks. StayReady’s outbound links omit the address and coordinates.

### High, Medium, and Low by hazard

| Hazard | Address result and rule | What is needed for a fuller risk estimate |
| --- | --- | --- |
| Flood | **High** for an explicit SFHA match. **Medium** for a Zone X subtype identifying the 0.2% annual-chance flood area. **Low** for Zone X with FEMA’s explicit minimal-hazard subtype. The implementation requires a reviewed polygon edition and a single effective printed Alameda County panel from the associated snapshot. Conflicting polygons, Zone D, levee-protected and shallow-flood subtypes, missing categories, and no intersection get no band. The report keeps the FEMA designation and panel date visible. | Review map updates and Letters of Map Change, and add stormwater, coastal, first-floor elevation and depth data as separate evidence. An effective FIRM supplies a mapped hazard class. A property or insurance determination can depend on later revisions or amendments. [FEMA zone definitions](https://emilms.fema.gov/is_0253b/assets/FB474F19-D5D4-41BE-8D58E1302D1A.pdf) · [FEMA map updates and amendments](https://msc.fema.gov/msccontent/Flood_Hazard_Mapping_Updates_Overview_Fact_Sheet.pdf) |
| Wildfire | **Medium** for an explicit Moderate zone, **High** for High or Very High, preserving the exact source category. The code accepts an effective State Responsibility Area designation or a match in Oakland’s separately registered adopted Very High overlay once that edition is reviewed. The Oakland overlay gives no hazard band outside its boundary. | Extend checks to other locally adopted boundaries. CAL FIRE’s classification uses fuel, terrain, weather and potential fire behavior over decades. The USDA Forest Service’s Risk to Homes raster is a candidate for relative risk for a generalized home. Actual home construction, ember resistance, defensible space, and evacuation needs belong in separate household guidance. [CAL FIRE severity methodology](https://osfm.fire.ca.gov/what-we-do/community-wildfire-preparedness-and-mitigation/fire-hazard-severity-zones) · [Forest Service risk data](https://wildfirerisk.org/download/) |
| Earthquake | Show each approved CGS investigation-zone match and its meaning. Fault distance stays a separate proximity result. For a future shaking band, test the revised USGS 2023 NSHM at a common benchmark (10% chance of exceedance in 50 years, also used in the County plan) with a declared reference site class. Pilot a display of ground motion in `g` before adopting cutoffs. | Compare the regional grid at its published 0.05° spacing with Alameda County and city maps and test interpolation and site-class sensitivity. Document units, model version, formation effects, and engineering review. Building type, retrofit and soil conditions affect likely damage. [USGS revised ground-motion data](https://www.usgs.gov/data/mean-seismic-hazard-curves-and-uniform-hazard-ground-motion-values-revised-2023-us-50-state) · [County plan, Figure C-14](https://www.alamedacountyca.gov/cda/planning/generalplans/documents/ResolutionExhibit1FinalHMP_AlamedaCo_Dec2021.pdf#page=119) · [CGS investigation zones](https://www.conservation.ca.gov/cgs/sh/seismic-hazard-zones) |
| Dam failure | Show every named approved hypothetical inundation match. The summary prioritizes showing which dam and scenario intersected the address. The current boundary service does not support a High/Medium/Low failure-likelihood band. | If access and review permit, show depth and arrival time by scenario as consequences. Coverage is limited to published scenarios and an empty response cannot establish a property is outside all inundation areas. [California DSOD inundation maps](https://water.ca.gov/Programs/All-Programs/Division-of-Safety-of-Dams/Inundation-Maps) |

The registered map editions still await named verification for production. StayReady uses automated point checks in local preview and explains unavailable findings in the public report. ZIPs and local mitigation plans provide area context. FEMA’s National Risk Index compares census tracts or counties and includes expected annual loss and social factors. [FEMA National Risk Index technical documentation](https://www.fema.gov/sites/default/files/documents/fema_national-risk-index_technical-documentation.pdf)

### County and city plan comparisons

- **Oakland.** Council adopted the 2026–2031 plan on June 2, 2026. The adopted PDF’s Table 17-1 (PDF p. 317) reports earthquake High (5.0), wildfire High (4.8), flood Medium (2.9), and dam failure Low (1.6) for the city. The index weights probability and impact at 30% each, spatial extent at 20%, warning and climate change at 10% each, and applies an additional qualitative adjustment for earthquake and wildfire. Those inputs concern the planning area, including disruption and displacement. Match saved draft extracts against this edition before any claim-level rollout. [Council adoption](https://oakland.legistar.com/MeetingDetail.aspx?G=OAKL&GUID=0F9B896B-D5D2-4BAC-960C-6C61C7A38239&ID=1416171) · [Adopted plan, Table 17-1](https://www.oaklandca.gov/files/assets/city/v/1/fire/documents/emsd/lhmp/2026-2031-local-hazard-mitigation-plan.pdf#page=317)
- **Unincorporated Alameda County.** The 2021 plan was adopted in March 2022. Its ground-shaking model supplies a regional benchmark and mapped variation. The county’s planning scope and incorporated city plans must be identified separately. [Alameda County plan and adoption](https://gsa.acgov.org/our-work/initiatives/local-hazard-mitigation-plan/)
- **Fremont.** The adopted 2024 Tri-City plan’s Fremont Annex A.4 combines community assets, exposure and vulnerability for mitigation planning, including different housing and infrastructure impacts. A citywide rank cannot answer whether an address is in a Fremont-adopted wildfire zone. [City adoption and plan](https://www.fremont.gov/residents/emergency-preparedness/mitigation) · [Fremont Annex A](https://www.fremont.gov/home/showpublisheddocument/16771/638666628990070000#page=12)
- **Berkeley and Alameda.** Berkeley adopted its 2024 plan in March 2025. Alameda adopted its 2026 plan in September 2026 and reports FEMA approval effective September 16. Alameda considers stormwater, coastal flooding and groundwater rise in addition to FEMA flood zones. These plans support local context and follow-up actions. The archived draft extracts remain tied to their own editions. [Berkeley adopted plan](https://berkeleyca.gov/your-government/our-work/adopted-plans/local-hazard-mitigation-plan-lhmp) · [Alameda adopted plan](https://www.alamedaca.gov/Departments/Planning-Building-and-Transportation/Sustainability-and-Resilience/Climate-Adaptation-and-Hazard-Mitigation-Plan)

### Wildfire controls for Oakland and nearby jurisdictions

Oakland’s Ordinance 13851 C.M.S. expanded the Very High designation to the city’s WUI Fire Area. The city viewer uses `FireSeverityZone_LRA/FeatureServer/0`. On December 5 Pacific time the county address-point lookup and live city service returned the following values. These are public validation controls for the municipal layer package. [Oakland ordinance](https://oakland.legistar.com/LegislationDetail.aspx?GUID=E7842042-FF47-441D-A2E5-7859C4A2B335&ID=7358331) · [City layer](https://services.arcgis.com/9tC74aDHuml0x5Yz/arcgis/rest/services/FireSeverityZone_LRA/FeatureServer/0)

| Public control | WGS84 point (lat, lon) | Oakland feature `HAZ_CLASS` | Live CAL FIRE LRA recommendation |
| --- | --- | --- | --- |
| Montclair Library | 37.83194393, -122.21419131 | Very High | `NonWildland` |
| Oakland Fire Station 25 | 37.80903800, -122.19155701 | Very High | `NonWildland` |
| Joaquin Miller Community Center | 37.81153891, -122.17978075 | Very High | Very High |
| Oakland City Hall | 37.80539682, -122.27278362 | No feature returned | `NonWildland` |

StayReady’s archived state snapshot agreed with these state results after excluding the `NonWildland` class. The state recommendation service and Oakland’s named local layer have different coverage. [CAL FIRE LRA layer](https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services/FHSALRA25_v1_All/FeatureServer/0)

The next Oakland data review can use these controls and a shared-boundary case. Check that the service polygon is identical to the enacted map, record the edition and reuse terms, and compare both sides of the expanded boundary with the city viewer. Use the equivalent process for Berkeley’s `Portal_Fire/MapServer` High and Very High layers (3 and 4), Fremont Ordinance 10-2025, and the County’s adopted February 24, 2025 LRA exhibit. Ordinance evidence and resident map links are recorded in the [adoption matrix](../data/geospatial/calfire_lra_adoption_matrix.json).

The Oakland data source passed the live Montclair Library, City Hall, and mapped vertex comparisons. The wider live comparison flagged one CGS control where the Oakland East fault-rupture match persisted and the service changed its quadrangle field from a single name to a list. The current report uses the confirmed intersection. The change still needs review against the CGS viewer and edition metadata. [Evidence verification report](evidence-verification-report.md) · [CGS Earthquake Zones of Required Investigation](https://www.conservation.ca.gov/cgs/sh/eqzapp)

For later household personalization, prioritize a few optional inputs tied to actions, such as ground-floor living and drainage for flood, retrofit and building construction for shaking, and ember openings or evacuation support for wildfire. Keep those answers session-scoped and label them as reported household factors. A change in preparedness can change the recommended actions while the official map finding remains tied to the selected point.

## June 2026 baseline audit

### Rating-label inventory

| Label family | Current source/code | Scope and meaning | Address-valid? | Classification |
|---|---|---|---|---|
| `High`, `Medium`, `Low` probability and impact | `data/hazard_priority/jurisdiction_hazard_rankings.json`; `hazard_priority.calculate_citywide_priority()` | Jurisdiction planning categories. Oakland records currently cite a draft LHMP table. | No. Display only with visible jurisdiction, source status, and exact citation. | Valid jurisdiction category when eligible; otherwise withheld |
| Official LHMP priority (`High`, `Medium`, `Low`) | Same ranking records and exact source table | Official or draft jurisdiction-wide planning priority, not property risk. | No. | Valid jurisdiction category with scope/status disclosure |
| Oakland combined scenario rating | `official_area_rating_for_hazard()` | Plan-area scenario summary using documented categorical combination. | No. | Valid plan-area context only after evidence/review eligibility |
| FEMA zone/category including SFHA and Zone AE/X | FEMA GIS result in `hazard_engine` | Address-point mapped flood category. | Yes, as the exact mapped category only. | Valid mapped-zone category |
| CAL FIRE Moderate/High/Very High FHSZ | CAL FIRE GIS result in `hazard_engine` | Address-point mapped fire-hazard severity category. | Yes, as mapped severity—not annual probability or expected loss. | Valid mapped-zone category |
| CGS Alquist-Priolo, liquefaction, earthquake-landslide matches | CGS structured records | Positive address-point regulatory/hazard-zone intersection when `matched=True`. | Yes, as an intersection only. | Valid address-level category |
| Fault distance/proximity | USGS/CGS fault check | Distance to a mapped feature; not polygon membership. | Yes, as proximity context. | Valid address context |
| `Start here`, `Important preparedness priority`, `Keep in your plan` | `_classify_preparedness_priority()` / `merge_structured_result()` | Action ordering based on evidence and regional importance. | Yes, if clearly described as preparedness attention, not risk. | Preparedness context |
| `High/Moderate/Low` from `zip_risk_scores.csv` | Legacy compatibility code in `app.py` | Broad ZIP heuristic used only for explicit ZIP fallback. | No. | Legacy heuristic |
| `risk_level` derived from `exposure_level.title()` | `hazard_engine.merge_structured_result()` | Compatibility label that can resemble a risk rating while representing exposure state. | No for a universal address-risk claim. | Unsupported/misleading outside compatibility use |
| Confidence `High/Medium/Low` | source/evidence confidence fields | Confidence in evidence handling, not hazard likelihood or damage. | Only when visibly labeled confidence. | Evidence-quality category |

### Hazard-by-hazard gap

| Hazard | Jurisdiction probability / impact | Address exposure | Building vulnerability | Combining formula | Appropriate agency address category | Honest address H/M/L today? | Required work |
|---|---|---|---|---|---|---|---|
| Earthquake | Oakland draft values exist; Berkeley eligible values are incomplete | Fault proximity and CGS regulatory/hazard zones | Missing | None | CGS zone membership is available but is not overall risk | No | Adopted/reviewed jurisdiction evidence; shaking model; site/building vulnerability; validated loss or risk methodology; expert/legal review |
| Flood | Some jurisdiction planning context exists | FEMA mapped flood categories | Elevation, first-floor height, drainage, construction, insurance missing | None | FEMA flood-zone/SFHA category | No universal H/M/L | Preserve exact FEMA category; obtain validated depth/frequency and building-vulnerability methodology before any combined rating |
| Wildfire | Some jurisdiction planning context exists | CAL FIRE FHSZ severity category | Structure ignition, defensible space, roof/vents, access missing | None | CAL FIRE FHSZ category | No universal H/M/L | Preserve severity; add authoritative structure/community vulnerability and validated probability/loss method with expert review |
| Liquefaction | Regional earthquake context may exist | CGS liquefaction-zone membership | Foundation/soil/building response missing | None | CGS zone membership | No | Geotechnical/site data and a reviewed vulnerability/loss model; do not infer from zone membership alone |
| Earthquake-induced landslide | Regional earthquake context may exist | CGS earthquake-landslide zone membership | Slope, drainage, retaining structures missing | None | CGS zone membership | No | Site/slope and building vulnerability plus a reviewed consequence model |
| Tsunami | Draft Oakland planning categories may exist | CGS tsunami hazard-area membership | Elevation, evacuation ability, building vulnerability missing | None | Official tsunami hazard area | No | Preserve evacuation-area finding; authoritative intensity/depth plus vulnerability methodology would be required |
| Dam inundation | General/local-plan context may exist | Official scenario polygon match where available | Building and warning/evacuation vulnerability missing | None | Scenario inundation membership | No | Scenario provenance, applicability review, depth/timing where authoritative, and a validated consequence model |

### Minimum standard before an individual-address rating

StayReady would need all of the following—not simply more UI or code:

1. A hazard-specific scientific definition of the rating being claimed.
2. Authoritative exposure inputs with known dates, resolution, and uncertainty.
3. Relevant building/site/household vulnerability inputs collected lawfully and with consent.
4. A documented and externally reviewed method combining probability, exposure, vulnerability, and consequence without mixing incompatible categories.
5. Calibration and validation against suitable outcomes or authoritative benchmarks.
6. Claim-level citations, versioning, uncertainty disclosure, and review governance.
7. Legal, insurance, accessibility, privacy, and emergency-management review.

Until then, the product should present exact regional planning categories, mapped findings, proximity, non-matches, unavailable states, unknown vulnerability, and preparedness attention as separate concepts.

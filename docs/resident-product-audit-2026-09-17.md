# StayReadyNow: resident experience, data, code, and business audit

Audit performed September 17, 2026 (America/Los_Angeles; verification artifacts use September 18 UTC). Changes are local, uncommitted, and not deployed.

## Judgment

The useful product is **a local preparedness guide that helps a resident understand a place and take a practical action**. The map supports that task. The product should not suggest that a point-in-polygon lookup is a complete estimate of someone’s personal disaster risk.

There is meaningful engineering here: typed evidence, explicit unknowns, separate source/publication status, short-lived resident state, a source registry, bounded map payloads, and a substantial test suite. The interface nevertheless reads like a methodology document in places. Repeated qualifications, raw GIS attributes, long hazard cards, and overlapping visual systems make the experience harder than its core task needs to be.

The most valuable next investment is completing and communicating reliable coverage for a small number of hazards. All eight mapped datasets remain provisional. Under the supplied production configuration they are withheld. A polished front end cannot compensate for that gap.

## What was examined and verified

- Flask routes, address resolution, geospatial service/adapters, hazard engine, summary templates, map JavaScript, CSS, source registry, release controls, and existing tests and audit documents.
- Browser inspection of the local application, including a public civic address (Oakland City Hall), keyboard autocomplete, summary, action completion, map controls, and responsive layout.
- Official agency documentation and current competitor product information, linked below.
- Baseline: 393 Python tests passed. After the main changes and three regression cases: 396 passed, with five third-party SWIG deprecation warnings.
- Five additional JavaScript behavior cases exercise boundary HTTP failure, source error, empty response, area fitting, and preservation of address zoom. They passed using Node built-ins, without a browser or network.
- Evidence verifier: 34 deterministic cases passed, zero mismatch/failure, six scope-review skips. Live comparison: 26 passed, zero failures or unavailable results.
- Source-change monitor: zero tracked change tasks. This checks registered local files and selected remote metadata, not every upstream feature or all map editions.
- Technical release validator passed. Strict public-beta validation still reports seven existing external/operational blockers.

This is not a parcel survey, independent accessibility certification, production load test, penetration test, or complete revalidation of every local-plan statement. The running local configuration permits provisional previews; production’s verified-only configuration behaves differently. I did not change approvals, dataset versions, or human-review records.

## Prioritized findings

Effort ranges are planning estimates for a developer familiar with the repository, excluding external reviewer scheduling.

| Priority | Finding and user consequence | Action | Status / effort |
|---|---|---|---|
| P0 | Eight of eight datasets are provisional. Production can truthfully return unavailable checks for the core proposition. | Review exact editions with a GIS/emergency-management reviewer; approve only supported claims. Show availability before residents commit to entering an address. | Still open; external review plus 1–2 days UI work |
| P1 | ZIP boundary failure drew an arbitrary Oakland-area rectangle and called it loaded. Users could mistake invented geometry for an actual boundary. | Draw nothing on failure; preserve other layers and provide an explicit retry state. | Fixed locally |
| P1 | Map header said “Address point checked” regardless of which source checks had run. | Separate selected location, visible overlay, and address result. | Fixed locally |
| P1 | Static legend colors disagreed with flood rendering; it listed invisible layers and omitted tsunami. | Generate a key for layers actually on the map using the rendering palette. | Fixed locally |
| P1 | A late ZIP fetch could zoom away from a selected address. | Fit ZIP bounds only for area views. | Fixed locally; behavior-tested |
| P1 | Pan/zoom suggests exploration, but overlays are bounded to a selected ZIP or nearby window and do not reload with the viewport. | Add explicit loaded-area boundary/shading and a deliberate “Search this area” action with limits, cancellation, and caching. | Limitation disclosed now; full solution 2–4 days |
| P1 | Address autocomplete sends `q` in a GET URL. Temporary application state does not prevent access logs or upstream request logs retaining address text. | Use a CSRF-protected POST for first-party autocomplete; inspect hosting/proxy logs and redact query strings and request exceptions; update privacy wording for map tile providers. | Open; 1–2 days plus hosted verification |
| P1 | Remote publication approval is associated with a registry version, but queries hit mutable live services. Schema/version checks can miss changed polygons. | Track service edit metadata and content fingerprints or reviewed snapshots; queue re-review when content changes. Define freshness and outage policy per source. | Open; 3–5 days initially |
| P1 | Source coverage bounds are coarse. A non-intersection alone is not proof that a location was surveyed or that a dataset covers it. | Explicitly distinguish “outside mapped zone” from “not evaluated / outside surveyed coverage,” using coverage/index layers where available. | Open; hazard-dependent, 3–7 days |
| P2 | Homepage exposes internal terms such as “eligible,” “deduplicated,” and “citation-backed claims.” | Lead with the resident’s question and plain-language benefit; keep provenance in details. | Fixed in primary copy |
| P2 | Map controls compete with cartography; transient messages cover it; “Show all” creates visual clutter. | Side controls on desktop, compact horizontal groups on mobile, persistent states, clear layers, one initial relevant overlay. | Fixed locally |
| P2 | Flood popups dump raw GIS columns before explaining the zone. | Lead with category/subtype and meaning; put attributes in a disclosure. | Fixed locally |
| P2 | Summary’s useful action is far below repeated evidence/interpretation blocks. | Direct jump navigation now; next, promote a compact first-action panel and collapse repeated absent local-plan context. | Partial; next pass 1–2 days |
| P2 | A drought card linked to “relevant” map layers even though the map has no drought layer. | Only offer that link for supported map hazards. | Fixed locally |
| P2 | Home, map, resources, and about pages have competing styles and dense secondary text. | Shared visual layer, restrained green/ink palette, consistent borders/type/spacing, clearer resource CTAs. | First pass implemented |
| P2 | Prepare does not make the hazard library discoverable; some guide links target a missing `#location` anchor. | Link the learning library from Prepare; point guide entry links to `#get-started`. | Fixed locally |
| P2 | Much of UI testing checks strings rather than actual browser behavior. Tests can pass with visual or state bugs. | Add a small maintained browser smoke suite for real search, empty/withheld/error states, layer toggles, 390px layout, keyboard and print. | Manual checks and boundary tests added; broader suite open |
| P3 | `app.py` is roughly 3,000 lines, `map.html` roughly 1,400, and legacy CSS over 5,200. New styling currently overrides older styling. | Incrementally extract map controller, map style definitions and route groups; remove unused CSS after visual coverage exists. | Deliberately deferred; not a framework rewrite |

## What the address and datasets actually support

### Address resolution

County address points and official jurisdiction checks are a good foundation. Keep the chosen address visible and editable. A geocoder match score is not a measured positional error radius. An address point is not a parcel outline, building footprint, floor elevation, or unit-specific vulnerability assessment.

The civic-address journey successfully resolved Oakland City Hall and produced a summary during this audit. That demonstrates the route, not accuracy for every county address. Add a regularly exercised acceptance matrix covering apartment units, abbreviations, duplicate street names, new development, borders, and unavailable providers. Existing civic fixtures are a useful starting point.

In `county_location_service.py`, a county request exception exits the suggestion path before `_world_candidates()` is reached; the fallback is used when the county returns no matches, not every outage. Decide whether a provider failure should offer the credentialed fallback or a clear user choice. Do not silently replace an address with a nearby different building.

### Dataset meaning and gaps

| Source | Defensible resident explanation | What must not be inferred / next improvement |
|---|---|---|
| FEMA flood maps | “This selected point intersects the returned FEMA zone; here is its exact category.” | No building-damage forecast, drainage guarantee, or complete future flood model. Retain `FLD_ZONE`, `ZONE_SUBTY`, SFHA status, and panel effective date. Distinguish shaded and unshaded X. |
| CAL FIRE FHSZ | “This is the mapped fire hazard severity category.” | Hazard is not complete risk after home hardening or mitigation. Keep effective SRA and 2025 LRA recommendations distinct; verify local adoption separately. |
| CGS fault rupture, liquefaction, earthquake landslides | “This point intersects a published investigation/hazard zone.” | A fault trace is not a fault-rupture zone, and distance to a fault is not a shaking/damage score. Earthquake-induced landslides are not all landslides. Audit evaluated-area coverage. |
| CGS tsunami areas | “This is mapped tsunami planning context.” | It is not a current warning, an evacuation order, or a prediction that flooding will occur. Retain exact source edition and classification. |
| DWR/DSOD inundation | “This point intersects a published hypothetical dam-failure scenario.” | Not probability of failure, current dam condition, or official evacuation routing. Preserve multiple scenario identities. |
| Local hazard mitigation plans | “This plan discusses this hazard at this community/city/county scope.” | Do not assign a citywide ranking to a building. Keep draft/adopted status, source page/table, claim review, and geography explicit. |

The distinctions above align with [CAL FIRE’s hazard-versus-risk explanation](https://osfm.fire.ca.gov/what-we-do/community-wildfire-preparedness-and-mitigation/fire-hazard-severity-zones), [FEMA’s zone definitions](https://www.floodsmart.gov/flood-zones-and-maps/what-is-my-flood-zone), [CGS’s seismic mapping program](https://www.conservation.ca.gov/cgs/sh), and [DWR’s inundation mapping information](https://water.ca.gov/programs/all-programs/division-of-safety-of-dams/inundation-maps).

One specific wording error was corrected: the map’s explanation conflated Zone X with undetermined flood hazard; Zone D is the undetermined category. The refreshed popup retains subtype text instead of manufacturing a shaded/unshaded determination from `X` alone. The map category function now recognizes V and additional A categories.

The current fault registry lacks recorded retrieval/effective dates and confirmed lineage. Prioritize resolving that before promoting fault proximity as a trust signal. Current records for other services also have edition/date gaps; a successful network response is not an edition review.

Live fixture success does not eliminate edge cases. In particular, `ArcGISFeatureServiceAdapter.check_point()` should explicitly reject unexpected truncation and missing required classification fields rather than potentially treating them as ordinary non-matches. `query_geojson()` calculates partial status after match-value filtering, which can conflate excluded categories with incomplete retrieval. These are follow-up adapter hardening tasks.

### Public data worth adding, in order

1. **Coverage and freshness metadata for existing checks.** This improves every result more than a ninth hazard layer.
2. **Reviewed earthquake shaking context.** It addresses an important gap left by fault-distance and regulatory-zone layers. Select an appropriate USGS/CGS product and communicate its scenario or probability/time horizon; do not invent an overall earthquake score.
3. **Heat, smoke, power-outage and access-oriented preparedness guidance.** These matter even outside colored zones. Begin with official explanations and handoffs, rather than claiming precise exposure from coarse regional datasets.
4. **Local alert, cooling/clean-air and assistance handoffs.** Operational links need owners and maintenance. Clearly separate preparedness information from time-sensitive availability.
5. **Coastal change or additional flood context**, only after source edition, coverage, scenario and timeframe can be explained well.

Do not import census-tract or ZIP-level indicators into an address risk score. Do not infer renter, disability, financial, or health vulnerability from neighborhood statistics.

## Recommended page experience

**Home:** one purpose, one address field, a useful civic example, supported geographic area, honest availability and a short privacy explanation. Optional household information should remain optional. Consider shortening the update signup to email and consent after there is a functioning communication workflow.

**Summary:** selected location → coverage status → three most useful findings → one practical action → optional map/details. Use “Mapped match,” “No mapped match in this source,” and “Not checked” consistently. Show important missing checks near the top. Avoid making “General awareness” look like a low-risk score. Preserve all findings through a clearly labeled expandable section.

**Map:** the resident should be able to explain one selected layer after ten seconds. Keep location, layer visibility, and address findings separate. The implemented sidebar/key is a first step; a mobile bottom sheet and explicit loaded-area boundary are the next larger improvement. Allow a small number of comparisons rather than encouraging every overlay at once.

**Prepare:** organize by tasks: receive alerts, make a plan, gather supplies, adapt to household needs. Link to official instructions. Current changes make these destinations clearer and expose the learning library.

**Hazard guides:** definition → why it matters → what the source says → practical actions → sources. Distinguish general guidance from selected-address evidence. Keep preparedness and emergency response instructions clearly separate.

**Sources:** answer “Who produced this?”, “What edition?”, “When checked?”, “Where covered?”, and “What can I conclude?” Show pending integration honestly, without making residents read the entire verification process.

**About/feedback/privacy:** state who maintains it, geographic scope, limitations, and a simple correction channel. Reduce broad mission language in favor of maintenance ownership and observable facts. Privacy should explain temporary state, application logging, and third-party map/geocoding requests separately.

The current pass updates the main pages and shared visual style; it does not redesign every legal form or replace the whole hazard-guide content system.

## Realistic business assessment

**Yes, it could earn money. The most plausible early business is a small service-led preparedness offering supported by software. A consumer subscription or national hazard-data company is a much harder proposition with the current assets.**

### Competitive reality

| Alternative | Existing value | Implication for StayReady |
|---|---|---|
| FEMA, CAL FIRE, CGS and local agencies | Authoritative public maps and guidance | Access to the underlying maps is not a strong paid differentiator. Win on understanding and useful completion. |
| Watch Duty | Free standard offering; $24.99/year Basic and $99.99/year Pro; organizational plans | There is willingness to pay for additional features, but substantial free functionality creates a high bar. Do not try to win by adding a generic live incident map. [Current membership page](https://www.watchduty.org/get-involved/join). |
| Genasys Protect | Public evacuation-zone information and alert-related help | Hand residents to established operational tools rather than implying your planning map is an evacuation service. [Public-user documentation](https://help.genasys.com/articles/help-for-gp-users). |
| First Street | Commercial climate-risk data, API and enterprise licensing | Competing on proprietary risk modeling would require different data, validation and capital. [API documentation](https://docs.firststreet.org/api), [licensing information](https://help.firststreet.org/hc/en-us/articles/9785701225623-Licensing-First-Street-Data). |
| Ready.gov | Free household and business preparedness material | A checklist alone has little pricing power. Facilitation, local adaptation, maintenance and demonstrated participation are more sellable. [Ready.gov](https://www.ready.gov/), [Ready Business](https://www.ready.gov/business). |

These sources establish competing offers, not demand for StayReady. No customer interviews, signed contracts, traffic analytics, acquisition costs or willingness-to-pay evidence were provided. A defensible market-size forecast is not available from this audit.

### Who could pay and for what

The resident is the beneficiary. A local employer, community organization, housing/community program, college, or sponsor could be the buyer. Sell a defined activity: a branded preparedness session or campaign, reviewed local materials, facilitator support, accessibility accommodations, maintenance and an aggregate outcome report. Housing-related buyers should receive preparedness tools, not resident/property screening scores.

Start with an organization that already runs preparedness activities and can recruit participants. Libraries/CERT groups may be excellent distribution partners without owning a budget. Identify the payer separately. Government can become a customer, but procurement and review make it a poor assumption for fast first revenue.

### Prices to test—not established market rates

| Initial offer | Hypothesis | Deliverables |
|---|---:|---|
| Facilitated workshop | $500–$1,500 | One bounded session, reviewed materials, civic demonstration, short debrief |
| Sponsored local pilot | $1,500–$5,000 | One audience/campaign, configuration, facilitation, support and aggregate results |
| Continuing program | $250–$750/month | Explicitly bounded maintenance, quarterly activities and reporting; no emergency uptime promise |

These are deliberately modest discovery offers. Earlier repository documents proposed larger program contracts; those should remain later hypotheses until delivery costs and actual buyer demand are known. Do not launch all three offers at once.

**Illustrative economics:** four $2,000 pilots produce $8,000 gross revenue. Ten organizations at $3,000/year produce $30,000 recurring gross revenue. Neither is profit. A $3,000 pilot using 40 hours of labor valued at $50/hour plus $500 of review/hosting/other direct cost leaves $500 before general overhead and tax. If every client requires bespoke GIS review and content, the business behaves like consulting; higher prices or repeatable delivery are necessary.

Consumer payments can be tested later for optional convenience or supporter benefits. Basic map interpretation and official handoffs should remain free. Advertising, preparedness affiliate links and donations may supplement income but are weak first business models without a sizable audience; sponsorship must not affect risk explanations. Selling resident location data would undermine the central trust proposition.

### A 30-day demand test

1. Interview ten potential organizational buyers about their current preparedness activity, audience, budget owner, existing tools and measurement. Ask about past spending and workflow, not whether they like the idea.
2. Recruit two design partners with specific access to adult participants and reviewer support. Use a reviewed civic demonstration while source approvals remain incomplete.
3. Offer one clearly scoped paid pilot. Ask for a paid commitment at a stated price, rather than collecting generic interest.
4. Measure whether participants can explain the map finding and its limitation, find official alerts, and complete a chosen action. Do not treat opening a link as preparedness completion.
5. Ask the buyer whether they would run and fund it again. Revise the offer if the audience benefits but no organization owns a repeatable budget.

A reasonable decision rule: pursue the business if you obtain one paid pilot and a credible renewal path with manageable delivery costs. If ten qualified conversations produce praise but no buyer, stop expanding features and change the offer. Sustainable side income is more plausible in the near term than venture-scale software revenue.

## Highest-value next steps

1. Review and activate a small, dependable core of flood, wildfire and seismic sources; be explicit about remaining coverage.
2. Close the logging/privacy and mutable-source freshness gaps.
3. Put one practical action near the top of the summary and test comprehension with residents, including renters and people with access needs.
4. Add visible map coverage boundaries and improve the mobile layer selector.
5. Validate one organization-funded pilot before adding accounts, AI chat, nationwide coverage or a consumer paywall.

The product becomes more professional when it is clearer, dependable and accountable. Visual refinement helps, but a resident understanding the limits and leaving with a useful next action is the outcome to optimize.

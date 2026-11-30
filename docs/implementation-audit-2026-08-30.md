# StayReadyNow implementation audit

**Audit date:** August 30, 2026  
**Scope:** live-preview review, repository architecture, safety and release
governance, privacy, accessibility contracts, resident journey, analytics,
performance, mobile behavior, search indexing, deployment configuration, tests,
and portfolio/growth readiness  
**Deployment action:** none; changes in this workspace have not been pushed or
deployed

## Executive assessment

The product has a strong civic-tech foundation: source-aware geospatial checks,
short-lived address state, explicit uncertainty, official handoffs, a useful
county focus, and unusually serious release governance for a portfolio project.

The initial audit nevertheless found a release-trust contradiction and several
production risks. The live interface called itself a public beta while the
canonical release artifact had zero resident sessions and no named safety, GIS,
accessibility, operations, or rollout approvals. Provisional datasets could
bypass the verified-only publication policy on some map and summary paths. A
wildfire map request could parse a 16 MB raw GeoJSON file and materially expand
worker memory. Address autocomplete lacked the complete keyboard combobox
interaction, and analytics counted submission as successful completion.

The feasible code, UX, operations, measurement, SEO, and documentation work is
now implemented locally and passes the verification evidence below. The product
is substantially safer and more usable, but it is still correctly a **limited
preview**, not an approved public beta. The remaining blockers require real
people, hosted credentials, accountable approvals, or authorized deployment;
they cannot be completed honestly in code.

## Priority findings and disposition

| Priority | Finding | Risk | Local disposition |
| --- | --- | --- | --- |
| P0 | Interface said “Public beta” while `english_public_beta.status` was `pending` | Misleading launch state and partner trust failure | Fixed: label derives fail-closed from the approval artifact and says `Limited preview · English only` until exact approval |
| P0 | Normal CI enforced only technical contracts, so a status-only edit could appear to promote the release | Governance bypass | Fixed: an approved status automatically invokes strict gates; a manual full public-beta workflow was added |
| P0 | Wildfire and fault paths could publish provisional data even when production required verified datasets | Unsupported public safety claim | Fixed: one publication decision now gates service, address, and map paths before file access |
| P0 | Hosted state could fall back to a per-process filesystem | Missing/incorrect results across workers and ineffective shared rate limits | Fixed: production, staging, and Render fail startup unless Redis is reachable; readiness verifies it |
| P0 | Personalized summaries and session-centered maps could be indexed or cached | Residential-location privacy and stale-result exposure | Fixed: private/no-store/noindex/noarchive headers, canonical suppression, and staging-wide noindex |
| P1 | `/api/health` could be healthy while required state or source artifacts were not ready | Broken instances receiving traffic | Fixed: Render and CI use `/api/ready` |
| P1 | Wildfire overlay parsed the 16 MB raw layer per process and returned a multi-megabyte response | High first-request latency, memory spikes, and low-cost-host instability | Fixed: deterministic display-only ZIP slices, 1 MB slice budget, 4 MB response budget, and 20/min limit; raw indexed data remains the address-evidence source |
| P1 | Address suggestions lacked a complete WAI-ARIA keyboard pattern and stale requests could replace newer results | Keyboard exclusion and wrong selection | Fixed: combobox/listbox semantics, active descendant, Arrow keys, Enter/Escape, aborts, and sequence protection |
| P1 | `address_search_completed` fired on form submission and action clicks were mistaken for action completion | Invalid funnel and false traction claims | Fixed: submitted, candidate-selected, summary outcome, and explicit action-completed events are separate and allowlisted |
| P1 | The summary ended in a resource directory rather than a measurable first action | Weak activation | Fixed: one checkable source-backed action with Done/Already done/Not now, browser-only generic progress, reset, and print |
| P1 | Mobile map controls formed a long vertical wall before the map | Poor mobile task access | Fixed: seven semantic groups become a horizontal scroll rail at the smallest breakpoint |
| P1 | Hero and logo delivery used oversized raster files | Slower mobile load | Fixed: 11 KB logo and responsive 44/92 KB hero variants with intrinsic sizing |
| P2 | Sitemap covered only three of nine real public hazard pages | Missed search discovery | Fixed: all nine indexable hazard pages are included; personalized summaries remain excluded |
| P2 | Repository lacked a recruiter-ready README, current business analysis, pilot offer, and outcome-safe case study | Portfolio and partnership friction | Fixed: added professional README and product, business, research, pilot, roadmap, and portfolio materials |

## Release and safety governance

### What changed

- Resident-facing release copy is computed from
  [`data/release_approvals.json`](../data/release_approvals.json), failing closed
  on a missing, malformed, or unapproved status.
- [`scripts/validate_release.py`](../scripts/validate_release.py) now treats an
  `approved` release status as a demand to satisfy the full strict contract.
- [CI](../.github/workflows/ci.yml) retains fast technical validation, while the
  [manual public-beta gate](../.github/workflows/public-beta-gate.yml) verifies
  source contracts, all external approvals, and the full test suite.
- Automated output is still prohibited from acting as named human approval.

### Current gate result

The technical release contract passes. The strict public-beta validator fails on
the correct seven blockers:

1. English critical journey lacks documented safety review.
2. Mapped datasets are not verified or explicitly unavailable.
3. Mapped-data methodology lacks named external approval.
4. English public-beta usability research is incomplete.
5. Independent WCAG 2.2 AA approval is missing.
6. Production operations and credentials are not confirmed.
7. Staged rollout is not authorized.

This failure is a product control, not a test defect.

## Data publication and result integrity

The code now asks two different questions explicitly:

1. **Can the adapter technically check this source?**
2. **May the exact registered edition support a public claim?**

When `STAYREADY_REQUIRE_VERIFIED_DATASETS=1`, a provisional wildfire or fault
dataset is withheld before raw file access. Address results and map endpoints
return `not_checked` plus `withheld_pending_verification`, rather than an empty
layer that could be misread as a non-match. Cache keys include publication mode,
so a provisional local preview result cannot be reused under verified-only
policy.

The resident summary continues to separate:

- a mapped match;
- no mapped match in the checked source;
- proximity context;
- local-plan context;
- unavailable or withheld evidence;
- unknown building and household vulnerability; and
- practical actions.

No universal property-risk score was added.

## Privacy and deployment posture

### Resident data

- The browser cookie contains an opaque result token.
- Exact address and coordinates remain in expiring server state.
- Personalized results are not shareable by address-bearing URL.
- Summary and personalized map responses are `private, no-store` and
  `noindex, nofollow, noarchive`.
- Canonical metadata is suppressed on personalized results.
- Analytics rejects address, coordinate, ZIP, household, name, email, phone,
  query, and free-text properties.
- Action progress stores only a generic action ID and status in the browser.

### Hosted runtime

- Production and staging require a 32-character-or-longer secret.
- Production, staging, and Render require reachable shared Redis state.
- `/api/ready` checks ephemeral state, shared-state backend, registered sources,
  and required local artifacts.
- Secure cookies and HSTS apply to deployed environments.
- Staging emits global noindex headers and a `Disallow: /` robots policy.
- Versioned static assets receive an immutable one-year cache policy;
  unversioned assets receive one hour.

These are configuration contracts. They do not prove that the current live host
has every credential, monitor, backup, or rollback owner; the operations gate
remains pending until an authorized operator records that evidence.

## Resident journey

### Address entry

The search now exposes a proper combobox/listbox relationship with:

- `aria-expanded`, `aria-controls`, `aria-activedescendant`, and
  `aria-selected`;
- ArrowDown/ArrowUp navigation, Enter selection, and Escape dismissal;
- cancellable requests and stale-response suppression; and
- a public Oakland City Hall fixture that still uses the normal county-match
  path.

The public fixture is suitable for demos and screenshots. Residential addresses
should not appear in a portfolio, issue, or pilot report.

### Summary activation

The summary now prioritizes one source-backed action and offers:

- Done, Already done, and Not now;
- an accessible live status;
- browser-only progress persistence and clear control;
- a print-friendly plan; and
- an `action_completed` event distinct from a link click.

The primary product metric should be resident-confirmed actions per 100
successful summaries, protected by comprehension, privacy, accessibility, and
false-all-clear guardrails.

## Performance

### Wildfire map before

The audited path loaded the full 16 MB `FireHaz.geojson` into a web process,
filtered it at request time, and could return roughly 3.46 MB. The initial test
observed about 1.01 seconds for the first response and a worker peak-RSS increase
from roughly 14 MB to 207 MB. Parallel cold requests increased pressure further.

### Wildfire map after

[`scripts/preprocess_calfire_wildfire.py`](../scripts/preprocess_calfire_wildfire.py)
now creates 49 deterministic ZIP-clipped display files totaling about 2.0 MB.
The largest is approximately 423 KB. The processing manifest records input
checksums and explicitly marks the output as unsuitable for address evidence.

Local first-request measurements from a fresh process:

| ZIP | Features | Response | Elapsed | Peak RSS change |
| --- | ---: | ---: | ---: | ---: |
| 94619 | 11 | 46,993 bytes | 7.6 ms | approximately 1.1 MB |
| 94550, largest slice | 23 | 423,930 bytes | 20.7 ms | approximately 3.8 MB |

These are local measurements, not a production service-level objective. Hosted
latency and memory should be captured after an authorized staging deployment.

### Image delivery

| Asset | Previous | Current use |
| --- | ---: | ---: |
| Navigation logo | approximately 808 KB | 11 KB, 96 px source |
| Hero | oversized single raster | 44 KB mobile and 92 KB desktop variants |

## Mobile and browser verification

The end-to-end journey was tested in the in-app browser against local Gunicorn:

1. Home rendered `Limited preview · English only` with no desktop overflow.
2. Oakland City Hall populated the normal address combobox.
3. ArrowDown selected the visible county option and set the active descendant.
4. Enter committed the opaque candidate ID.
5. The private summary rendered without a canonical and with noindex metadata.
6. Selecting Done produced the expected accessible completion status.
7. At 390×844, the document width remained 390 px.
8. The map showed seven semantic groups in a 122 px horizontal rail and retained
   a 460 px-high map.
9. The map's nonvisual layer list remained available.
10. No browser console errors or warnings were observed.

This does not replace the required independent WCAG audit or moderated
assistive-technology sessions.

## Search and traction readiness

The sitemap now includes all nine real public hazard detail pages and excludes
the personalized summary. Staging and personalized experiences are nonindexable.
The site is technically better prepared for search, but broad acquisition is
not the correct next move while safety and accessibility approval remain open.

The recommended sequence is:

1. recruit reviewers and required sessions;
2. run two closed partner pilots;
3. publish reviewed, aggregate comprehension and action evidence;
4. submit the sitemap and publish a small number of useful, reviewed local
   pages; and
5. expand through partner and seasonal campaigns only after approval.

See the [market and business analysis](market-and-business-analysis.md) and
[90-day roadmap](90-day-product-growth-roadmap.md).

## Verification evidence

| Check | Result |
| --- | --- |
| Full Python test suite | 393 passed; 5 third-party SWIG deprecation warnings |
| Focused publication/performance suite | 22 passed |
| Ruff fatal/static checks | Passed |
| Python compilation | Passed |
| Dependency audit | No known vulnerabilities found |
| Evidence gold set | 34 passed, 0 mismatch, 0 failed, 6 scope-review skips |
| Address-point index | Current |
| Location acceptance | 21 public/civic fixtures structurally passed |
| Local-plan claim queue | 75 candidates across 15 jurisdictions, all withheld for review |
| Technical release contract | Passed |
| Strict public-beta contract | Correctly failed on 7 external/operational gates |
| Local Gunicorn readiness | HTTP 200; all readiness checks true |
| YAML parse for CI, Dependabot, and Render blueprints | Passed |
| Git whitespace check | Passed |

## Remaining work that cannot be truthfully automated

- Name and obtain an emergency-management/GIS methodology reviewer.
- Name and obtain an English critical-journey safety reviewer.
- Review or explicitly withhold every public mapped dataset edition.
- Run eight moderated sessions across four county regions, including at least
  three access-needs participants.
- Close every critical comprehension or safety issue.
- Commission an independent WCAG 2.2 AA audit and close critical and serious
  findings.
- Configure and verify production credentials, shared state, monitoring,
  rollback, and incident ownership on the actual host.
- Obtain staged-rollout authorization.
- Choose a repository license; no license was inferred on the owner's behalf.
- Deploy only after the owner reviews the changes and the relevant gates.

## Recommended owner handoff

1. Review the code and new product documents locally.
2. Choose a repository license and intended public/private source posture.
3. Recruit the two named reviewers and the independent accessibility auditor.
4. Use the session guide to fill the required research evidence.
5. Use the partner one-pager and outreach tracker for two closed design partners.
6. Configure a staging environment and have an authorized operator verify the
   readiness, monitoring, rollback, and credential evidence.
7. Run the manual public-beta gate.
8. Only after it passes, authorize a staged deployment and measured campaign.

# StayReadyNow 90-day product and growth roadmap

**Planning date:** August 29, 2026  
**Current channel:** limited English-only preview  
**Primary objective:** prove that residents can correctly interpret available
evidence and complete one useful preparedness action through a trusted partner
workflow.

This roadmap does not override the structured release gates in
[`data/release_approvals.json`](../data/release_approvals.json). Traffic, dates,
or automated tests cannot substitute for named safety, research, accessibility,
and operational approval.

**Local implementation snapshot (August 30, 2026):** the repository now contains
the Days 1–21 engineering, resident-loop, analytics, asset, mobile-map, and
publication-safety work below, with 393 automated tests passing. These changes
have not been deployed from this workspace. The accountable review, hosted
operations confirmation, partner pilots, and measured growth work remain open.

## North-star and guardrails

North-star:

> Resident-confirmed preparedness actions per 100 successful summaries.

Guardrails:

- zero unresolved critical safety or comprehension findings;
- correct understanding that StayReady is independent and not an alert service;
- correct distinction between a mapped finding and overall property safety;
- unavailable sources never presented as negative or reassuring results;
- no sensitive analytics payloads;
- critical and serious accessibility findings closed; and
- successful, partial, failed, and expired workflows measured separately.

## Days 1–7: make preview operation truthful

### Engineering

- Keep resident-facing status at `Limited preview` while public-beta approvals
  remain pending.
- Make readiness, not a process-only health response, the hosting health check.
- Require shared expiring state in staging and production.
- Enforce the geospatial registry publication decision on every public summary
  and map path.
- Set personalized pages to `private, no-store` and `noindex, noarchive`.
- Keep staging out of search indexes and public canonical metadata.
- Add technical validation to hosted builds and a manual full public-beta gate.

### Exit criteria

- `/api/ready` truthfully reports shared-state readiness.
- A provisional wildfire or fault source cannot appear under verified-only mode.
- An address summary is not indexable, archivable, or cacheable.
- CI and focused safety/privacy tests pass.

## Days 8–21: complete the core resident loop

### Product

- Add one prioritized, checkable `Do this first` action to the summary.
- Support `Done`, `Already done`, and `Not now` without an account.
- Add a print-friendly plan without a shareable address-result URL.
- Add a public civic-location example that exercises the normal validation path.
- Make ZIP-only context visibly different from an address-level check.

### Accessibility and reliability

- Implement the complete keyboard combobox pattern and stale-request protection.
- Precompute or tightly bound wildfire/fault map delivery and rate-limit requests.
- Replace oversized navigation and hero assets with responsive variants.
- Establish a payload and latency budget from repeatable local/hosted tests.

### Measurement

- Measure landing, search start, candidate selection, submission, summary state,
  action completion, print, official handoff, and seasonal return.
- Permit only allowlisted event names and properties.
- Use coarse campaign identifiers; never use an address, coordinate, ZIP,
  household selection, email, or raw query/referrer as attribution.

### Exit criteria

- A keyboard-only resident can complete the public-fixture journey.
- Action completion is distinguishable from an action or source click.
- A failed or partial source remains correctly understood in internal testing.
- The core flow passes automated and manual browser checks at mobile and desktop
  widths.

## Days 8–30: complete accountable review

### External work

- Named emergency-management/GIS review of evidence and methodology.
- Named review of the complete English safety-critical journey.
- Eight moderated English sessions across four county regions.
- At least three sessions with participants who bring relevant access needs.
- Independent WCAG 2.2 AA audit.

Use
[`resident-research-session-guide.md`](resident-research-session-guide.md) for
the moderated workflow and evidence format.

### Exit criteria

- Zero open critical comprehension or safety findings.
- Zero open critical or serious independent accessibility findings.
- Real reviewer, research-owner, auditor, and evidence references recorded.
- The public-beta validator passes without fabricated or placeholder approval.

## Days 31–60: run two closed partner pilots

Use [`partner-pilot-one-pager.md`](partner-pilot-one-pager.md) as the initial
offer.

### Partner target

- Two trusted community organizations.
- 25–50 adult participants per pilot.
- At least one audience that materially tests language, disability/access,
  transportation, renter, older-adult, or caregiver assumptions.

### Deliverables

- co-branded but visibly independent landing page;
- QR campaign identifier with no location or personal information;
- public civic-location demo;
- facilitator script and printable plan;
- anonymized action and comprehension report; and
- issue log, owner, severity, remediation, and retest evidence.

### Supporting growth work

- Configure Search Console and Bing Webmaster Tools.
- Publish reviewed methodology and source-change material.
- Publish no more than three high-intent local pages until their usefulness and
  review workflow are proven.
- Configure double opt-in, unsubscribe, suppression, and deletion before sending
  a readiness email series.

### Exit criteria

- Two partner debriefs completed.
- A stable baseline exists for the north-star and guardrails.
- Every critical or serious pilot finding is closed or blocks expansion.

## Days 61–90: prove demand and publish evidence

### Business discovery

- Conduct ten structured interviews with likely champions and buyers: CERT
  trainers, librarians, CBO program leads, employer or school safety leads, and
  local emergency-management staff.
- Test campaign, annual-program, and jurisdiction-implementation packages.
- Seek one paid pilot or written letter of intent.
- Treat pricing as a hypothesis until buyers respond to a specific scope.

### Public evidence

- Publish an anonymized pilot impact brief.
- Add verified outcomes to the portfolio case study and resume bullets.
- Request a partner testimonial only after the partner reviews the result.
- If all release gates are complete, use an approved seasonal campaign such as
  the Great California ShakeOut or winter flood preparedness.

### Exit criteria

- One paid pilot, renewal, or letter of intent—or a documented decision to revise
  the buyer/problem hypothesis.
- Portfolio materials contain measured outcomes, not vanity traffic.
- Expansion decisions are tied to partner demand and funded review capacity.

## Explicitly deferred

- native mobile applications;
- real-time incident or evacuation alerts;
- AI-generated personalized safety advice;
- user accounts and long-lived household profiles;
- numeric property-risk scoring;
- statewide or multi-county expansion;
- unreviewed machine translation; and
- insurer, lender, legal-disclosure, or property-screening workflows.

Each would expand the product's safety, privacy, accessibility, legal, or
operational obligations before the core action loop is proven.

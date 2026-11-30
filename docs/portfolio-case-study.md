# StayReadyNow portfolio case study

> Draft for recruiter and interview use. Replace bracketed pilot fields only
> with reviewed evidence. Do not present this document as a resident safety page.

## Project summary

StayReadyNow is a live, privacy-first preparedness preview for Alameda County.
It translates official-source geospatial layers and local planning context into
plain-language findings, explicit limitations, and practical household actions.

The project explores a difficult product question: how can software make public
hazard data useful without inventing precision, exposing a resident's address,
or implying that an unavailable layer means a home is safe?

## My role

End-to-end product and engineering ownership:

- product framing and safety boundaries;
- resident workflow and accessible interface design;
- Flask application and server-rendered frontend;
- address resolution, geospatial evaluation, and evidence contracts;
- privacy, security, analytics, and expiring state;
- automated testing and source-change monitoring; and
- deployment, release governance, research planning, and partner discovery.

## Problem

Official hazard information is distributed across map viewers, emergency-alert
systems, planning documents, and long preparedness guides. These sources answer
different questions. A resident can easily mistake:

- a polygon match for a building-level prediction;
- distance from a mapped feature for regulatory-zone membership;
- citywide planning context for an address finding;
- a failed lookup for a negative result; or
- a preparedness website for an emergency-alert service.

The product needed to reduce that confusion without hiding uncertainty behind a
single score.

## Users and jobs to be done

Primary user:

- an Alameda County resident or caregiver who wants to understand available
  official hazard information and take a manageable next step.

Potential distribution partners:

- CERT and preparedness trainers;
- libraries, schools, neighborhood groups, and community organizations;
- disability, older-adult, renter, parent, and faith-based organizations; and
- local emergency-management and public-safety teams.

Core job:

> Help me understand what official sources currently say, what they cannot say,
> and what I can reasonably do next.

## High-stakes product constraints

### No false all-clear

Missing, stale, outside-scope, or failed evidence remains unavailable or not
checked. It cannot reduce a score or become reassuring copy.

### No blended property-risk score

Mapped zones, proximity, city planning context, building vulnerability, and
future-event probability are not interchangeable. StayReady keeps them typed and
separate.

### Exact-location privacy

The browser receives an opaque result token. Exact addresses and coordinates
remain in short-lived server-side state and are excluded from URLs, cookies,
analytics, and durable application records.

### Human approval is not automatable

Schemas, checksums, fixtures, and deterministic tests can support review, but a
named reviewer must approve an exact dataset version and safety-critical journey.
The release validator deliberately distinguishes technical success from external
approval.

### Accessibility is a release requirement

Keyboard operation, screen-reader semantics, non-map alternatives, clear error
recovery, comprehension research, and an independent WCAG 2.2 AA audit are part
of the release contract rather than post-launch polish.

## Solution

The application performs a bounded evidence workflow:

```text
resident input
    -> county address-point resolution
    -> official boundary validation
    -> short-lived server-side result state
    -> per-dataset publication and availability checks
    -> typed evidence evaluation
    -> plain-language findings, limitations, sources, and actions
```

The result experience separates:

- mapped polygon matches;
- proximity context;
- jurisdiction-level plan context;
- unavailable and not-evaluated checks;
- unknown building vulnerability; and
- official confirmation and emergency-service links.

## Architecture

| Concern | Implementation |
| --- | --- |
| Web application | Flask, Jinja, Gunicorn |
| Location resolution | Alameda County address points, official county boundaries, bounded ArcGIS fallback |
| Geospatial evaluation | Shapely, PyProj, Pyogrio, local snapshots and official services |
| Evidence contracts | Pydantic models, registry status, permitted/prohibited claims |
| Resident state | Opaque token plus expiring Redis-compatible server-side records |
| User interface | Server-rendered HTML, Bootstrap, Leaflet, accessible text alternatives |
| Analytics | PostHog event/property allowlist with sensitive fields excluded |
| Intake | Supabase-backed feedback and partner-interest workflows when configured |
| Operations | Render blueprints, readiness checks, source-change cron, staged-release contract |

## Engineering evidence

Current repository evidence—not user-impact claims:

- eight registered official-source geospatial dataset contracts;
- 15 jurisdiction planning-source inputs;
- a 40-case mapped-evidence gold set;
- 34 deterministic evidence passes, zero known mismatches, and six truthful
  scope-review skips in the current verification report;
- 393 automated tests across 41 test files;
- source-checksum and schema monitoring; and
- explicit technical, research, accessibility, operations, and rollout gates.

The product remains a limited preview because named external review, resident
research, accessibility approval, production confirmation, and rollout
authorization are not yet complete.

## Important decisions and tradeoffs

### I rejected a simpler numeric score

A single number would look easier to understand, but it would conceal differences
between source scope and quality. The product instead optimizes for traceability
and correct interpretation.

### I chose expiring state instead of accounts or shareable results

Accounts would add retention, authentication, recovery, and breach surface before
they were necessary. Shareable result URLs would risk exposing an address. An
opaque token and short expiry support the immediate workflow with less data.

### I kept alerting outside the product

StayReady is a preparedness and evidence-interpretation layer, not a real-time
incident service. The interface hands residents to AC Alert, emergency orders,
911, and official agencies rather than imitating them.

### I treated review state as data

Dataset and release status live in structured registries that tests and runtime
policy can inspect. This makes the difference between “the code ran” and “the
claim is approved” explicit.

## Validation plan

Before public-beta promotion:

- named emergency-management/GIS review;
- named review of the complete English critical journey;
- eight moderated sessions across four county regions, including three
  participants with relevant access needs;
- no open critical comprehension or safety finding;
- independent WCAG 2.2 AA audit with critical and serious findings closed; and
- confirmed shared state, monitoring, credentials, rollback, and staged rollout.

Pilot metrics to add when available:

- participants: `[N]`;
- successful summaries: `[N and %]`;
- participants completing at least one action: `[N and %]`;
- correct comprehension of mapped finding versus overall property safety: `[%]`;
- accessibility or trust issues found and closed: `[N]`; and
- partner renewal, testimonial, paid pilot, or letter of intent: `[evidence]`.

## Go-to-market hypothesis

Residents should not have to pay for core preparedness information. The initial
business hypothesis is partner-funded distribution:

- co-branded community preparedness campaigns;
- workshop and public-demo mode;
- professional translation and accessibility implementation;
- local source onboarding and maintenance; and
- privacy-safe aggregate outcome reports.

The near-term goal is two design partners and one paid pilot or letter of intent,
not broad consumer acquisition.

## What I would build next

1. Complete the required named safety, usability, and independent accessibility
   review.
2. Run two closed partner pilots and publish anonymized outcomes.
3. Confirm hosted credentials, monitoring, rollback, and staged rollout with an
   authorized operator.
4. Seek one paid pilot, renewal, or written letter of intent.
5. Expand language or geography only when reviewed partner demand funds the work.

## Resume bullets

- Built a live, privacy-first Alameda County preparedness preview that converts
  contracts for eight official-source geospatial datasets and 15 jurisdiction
  planning sources into citation-backed address findings and household actions.
- Designed a fail-closed evidence model that separates polygon matches,
  proximity, local-plan context, unavailable sources, and unknown building
  vulnerability, avoiding unsupported property-risk scores.
- Created a 393-test quality suite, deterministic evidence fixtures,
  source-change monitoring, privacy-allowlisted analytics, and short-lived
  server-side address state for a safety-sensitive civic-tech workflow.

After a real pilot, replace feature-oriented language with measured outcomes.

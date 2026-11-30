# StayReadyNow market and business analysis

**Research date:** August 30, 2026  
**Product status:** limited, English-only preview  
**Decision horizon:** next 90 days

## Executive verdict

StayReadyNow should not position itself as another emergency-alert app, generic
preparedness library, or proprietary property-risk score. Those markets already
contain authoritative government products, trusted nonprofits, well-funded
incident-intelligence products, and commercial climate-risk platforms.

The most credible initial position is narrower:

> The privacy-conscious last mile between official hazard information and one
> correctly understood household preparedness action, delivered through trusted
> local partners.

That position is differentiated by evidence provenance, explicit unknowns,
address privacy, local context, accessible explanation, and a measurable action
loop. It is also feasible for a small team because StayReady can hand residents
to official alert and response systems instead of trying to operate one.

The immediate go-to-market motion should be closed research and partner pilots,
not mass consumer acquisition. The structured public-beta approvals are still
pending, so September's preparedness attention should be used to recruit named
reviewers, access-needs participants, and two design partners. Broad promotion
should wait until the release gate is genuinely complete.

## How the market is structured

The apparent “disaster app” market is actually several markets with different
users, obligations, and economics.

| Category | Primary job | Representative products | Typical economics | StayReady implication |
| --- | --- | --- | --- | --- |
| Official preparedness and hazard portals | Publish authoritative guidance, maps, warnings, and public services | Ready.gov and the FEMA App; Cal OES MyHazards; Alameda County emergency resources and AC Alert | Tax-funded public service; free to residents | Link and interpret; never imply replacement or endorsement |
| Nonprofit preparedness and incident intelligence | Build trust, reach, and practical readiness before or during incidents | American Red Cross Emergency App; Watch Duty; 211 Alameda County | Donations, sponsorship, memberships, grants, and professional offerings | Trust and distribution are at least as important as software features |
| Enterprise public warning and critical-event communication | Send targeted, auditable communications to residents, visitors, employees, or customers | Everbridge and related mass-notification platforms | Enterprise subscription and public procurement | Do not build alerting; make official opt-in and handoff completion measurable |
| Property and portfolio climate-risk intelligence | Quantify modeled property or portfolio exposure for consumers and professional decisions | First Street Risk Factor/API; ZestyAI | Data licensing, API, analytics, insurance, financial, and enterprise contracts | A different scientific, regulatory, liability, and sales market; do not drift into it |
| Hazard-specific preparedness and protection | Combine a focused hazard experience with checklists, alerts, services, or physical mitigation | Frontline Wildfire | Free acquisition product supporting memberships, services, or hardware | Focused action flows can be valuable, but StayReady should remain multi-hazard and source-bounded |

### Official products set the trust baseline

[Ready.gov](https://www.ready.gov/) combines national preparedness guidance,
planning forms, kits, alerts education, and the FEMA App. The
[FEMA App](https://www.ready.gov/fema-app) adds preparedness guidance, weather
and emergency alerts for saved locations, shelters, and recovery resources.
California's [MyHazards](https://myhazards.caloes.ca.gov/) lets the public search
for earthquake, flood, fire, and tsunami information, while
[Alameda County's emergency portal](https://www.acgov.org/emergencysite/) directs
residents to AC Alert, evacuation status, and other official services.

StayReady cannot win by claiming greater authority. Its opportunity is to make
the boundaries between those sources easier to understand and to provide a
local, privacy-conscious action bridge back to them.

### Trusted nonprofits own important distribution channels

The [American Red Cross Emergency App](https://www.redcross.org/get-help/how-to-prepare-for-emergencies/mobile-apps.html)
offers free preparedness guides, National Weather Service alerts, maps, and
shelter information in English and Spanish with accessibility as a stated
design goal. [Watch Duty](https://www.watchduty.org/) delivers real-time fire and
flood intelligence through a nonprofit model; its public materials describe a
free tier, paid individual memberships, professional offerings, and a large
human verification network. [211 Alameda County](https://211alamedacounty.org/disasters-storms/disaster-services-and-relief/)
connects residents to multilingual human support and local services before,
during, and after emergencies.

The lesson is not to copy their feature sets. It is that preparedness adoption
depends on trusted messengers, recurring operations, human judgment, and clear
handoffs—not merely a polished map.

### Enterprise alerting is an adjacent buyer market, not a product roadmap

[Everbridge Community Engagement](https://www.everbridge.com/products/community-engagement/)
is built around opt-in databases and multichannel notifications for residents,
visitors, and employees. Alameda County already has a mass-notification system:
[AC Alert](https://www.acgov.org/emergencysite/documents/ACAlertSignUp.pdf) sends
voice, text, email, social, Nixle, and Wireless Emergency Alert messages.

StayReady should measure whether a resident reaches these services, but should
not store emergency contact profiles or send incident instructions. Alerting
would add 24/7 operations, authority, timeliness, deliverability, consent, and
life-safety obligations that are outside the current product.

### Property-risk platforms prove demand—and define a boundary

[First Street's API](https://docs.firststreet.org/api) provides per-location and
portfolio climate-risk products, models, and map layers; its documentation
describes risk scores, probabilities, and building-level damage outputs.
[ZestyAI](https://zesty.ai/) sells property-risk intelligence for insurance
decisions. These products show that organizations will pay for structured
physical-risk information, but their customers, models, inputs, approvals, and
liability profile differ from StayReady's preparedness workflow.

StayReady should preserve exact official categories and unknowns instead of
adding a universal property score. Entering underwriting, lending,
tenant-screening, disclosure, or valuation would require a separate business,
scientific, legal, and governance decision.

## Competitive position

This is a directional product comparison based on first-party public materials,
not a claim that every hidden or paid feature was tested.

| Product | Primary resident promise | Real-time role | Address or place context | Main action layer | Commercial model signal |
| --- | --- | --- | --- | --- | --- |
| Ready.gov / FEMA App | National preparedness, alerts, shelters, and recovery resources | Yes, weather and emergency alerts in the app | Saved locations | Plans, kits, protective and recovery guidance | Public service |
| Cal OES MyHazards | Discover selected California hazards around a location | No primary incident-operations role | Address/search radius | Recommended risk-reduction steps | Public service |
| Red Cross Emergency App | Prepare and receive expert information before, during, and after disasters | Yes, NWS alerts and live maps | Current and saved places | Short guides, tools, shelters | Free nonprofit product with sponsors |
| Watch Duty | Verified real-time fire and flood intelligence | Core product | Places, counties, incident areas | Monitor, alert, evacuation/shelter information | Nonprofit; free, membership, team, and professional tiers |
| First Street | Modeled property and portfolio climate-risk intelligence | Not an emergency-alert substitute | Property and portfolio | Exposure, probability, damage, and decision analytics | API, data, and enterprise licensing |
| StayReadyNow | Explain what checked official sources do and do not establish, then support one household action | Explicitly none; hands off to official services | Short-lived Alameda County address point or ZIP context | Source-backed first action, print plan, and official handoffs | Proposed free resident core plus partner-funded delivery |

## The defensible wedge

The current product can become meaningfully differentiated if it proves five
things in research:

1. Residents correctly distinguish a mapped match, a non-match, an unavailable
   check, local-plan context, and overall property safety.
2. A resident can use the product without creating an account or putting an
   address in a shareable URL, analytics event, or permanent application record.
3. The exact source version and publication state remain inspectable, and an
   unavailable or unapproved source fails closed.
4. The summary turns information into one completed action rather than another
   long resource directory.
5. A library, CERT team, school, employer, or community organization can run a
   repeatable activity and receive useful aggregate evidence without receiving
   residential addresses.

These are hypotheses until the required sessions and pilots produce reviewed
evidence. The code and documents now support the test; they do not prove the
market outcome.

## User, champion, buyer, and beneficiary

One person rarely fills every role in a civic preparedness sale.

| Role | Likely person | What they need | Evidence required |
| --- | --- | --- | --- |
| User | Resident, caregiver, renter, older adult, parent, volunteer | Clear scope, accessible journey, privacy, one manageable action | Completion and comprehension sessions |
| Champion | Librarian, CERT lead, CBO program manager, school/employer safety lead | A safe, easy activity that supports an existing program | Facilitator rehearsal and partner debrief |
| Buyer or sponsor | Local agency, foundation, employer, health system, utility, insurer community-benefit team | Defined audience, deliverables, governance, accessibility, and an outcome report | Pilot scope, budget, procurement path, reviewed impact evidence |
| Authority and reviewer | Emergency manager, GIS owner, accessibility auditor, counsel or privacy owner | Traceable claims, limitations, source versions, issue closure, and no implied endorsement | Signed review artifacts and release gate |
| Beneficiary | Household and broader community | Better readiness without added surveillance or false confidence | Longitudinal or repeat-campaign outcome evidence |

The early sales conversation should therefore start with the champion's
existing program and audience—not with a generic software demo.

## Recommended business model

### Keep the resident core free

Do not put basic hazard interpretation, safety limitations, or official handoffs
behind a paywall. Charging residents would compete poorly with free public and
nonprofit tools and could create an equity problem.

### Sell implementation and accountable delivery

The likely paid value is not access to a map. It is the reviewed work around it:

- campaign or workshop configuration;
- partner and audience discovery;
- accessibility and language implementation;
- source onboarding and scheduled maintenance;
- facilitator materials and rehearsal;
- privacy-safe measurement and a reviewed outcome brief; and
- issue triage, remediation, and retesting.

### Pricing experiments—not market claims

The following ranges are hypotheses to test in buyer interviews. They are not
quoted market rates and should not appear publicly until a real scope and buyer
validate them.

| Offer | Initial hypothesis | Included | Decision question |
| --- | ---: | --- | --- |
| Design-partner pilot | No fee to $2,500 | One closed session, civic demo, facilitator guide, issue report | Will a credible partner invest staff time and complete a debrief? |
| Sponsored community pilot | $5,000–$15,000 | Campaign page, rehearsal, 25–50 adults, accessibility planning, aggregate report | Will a sponsor pay for delivery and evidence rather than software access? |
| Annual local preparedness program | $15,000–$40,000/year | Several campaigns, source monitoring, training, reporting, accessibility maintenance | Is repeat engagement valuable enough to renew? |
| New-jurisdiction implementation | $30,000–$90,000 plus maintenance | Source inventory, GIS review, content, accessibility, research, deployment, governance | Can the review burden and procurement cycle support sustainable delivery? |

Discounting the first pilots can be rational only when the partner supplies
specific learning value: access-needs recruitment, trusted audience reach,
reviewer time, a public case study, or a defined paid follow-on decision.

### Funding routes to explore carefully

FEMA describes preparedness as a whole-community activity involving residents,
businesses, schools, nonprofits, faith organizations, media, and government in
its [National Preparedness System overview](https://www.usfa.fema.gov/a-z/nims/national-preparedness-system.html).
FEMA also operates preparedness grants for governments, first responders, and
some nonprofit activities. That establishes a relevant funding environment, not
automatic eligibility. A government or grant specialist must confirm program,
recipient, procurement, cost, and period-of-performance rules before any grant
claim is made.

## Go-to-market sequence

### Stage 0: finish accountable review

Use preparedness-season attention to recruit, not to imply launch:

- one named emergency-management or GIS reviewer;
- one named English critical-journey reviewer;
- eight moderated sessions across four county regions;
- at least three participants with relevant access needs;
- an independent WCAG 2.2 AA audit; and
- an authorized operations and staged-rollout owner.

The [resident session guide](resident-research-session-guide.md) and structured
release artifact define the evidence to capture.

### Stage 1: two closed design partners

Target organizations with an existing adult preparedness or resilience program:

- CERT or fire-preparedness trainers;
- public libraries and community centers;
- disability, older-adult, renter, parent, faith, and neighborhood groups;
- 211/VOAD-aligned community organizations;
- employer, hospital, college, or school safety teams working with adults; and
- a local agency willing to review but not prematurely endorse the product.

The offer is the 30-minute activity in
[partner-pilot-one-pager.md](partner-pilot-one-pager.md), not “buy my app.”

### Stage 2: publish measured proof

After the partner reviews the results, publish only aggregate, non-sensitive
evidence:

- successful and partial summary rates;
- action completion per 100 successful summaries;
- comprehension of mapped evidence versus overall safety;
- official alert or resource handoffs;
- accessibility and trust findings found and closed;
- partner renewal, testimonial, paid follow-on, or letter of intent.

Do not substitute pageviews for readiness outcomes.

### Stage 3: earn search and seasonal traffic

Once the public-beta gate is complete:

- submit the public sitemap to Google Search Console and Bing Webmaster Tools;
- maintain useful local hazard pages rather than generating thin ZIP pages;
- publish reviewed methodology and source-change notes;
- create seasonal campaigns around earthquake drills, winter flooding, heat,
  smoke, and preparedness month only when the content and operations are ready;
- invite partners to distribute a coarse campaign link or QR code; and
- use public civic examples in every screenshot and demonstration.

Search should compound reviewed content and partner trust. It should not be the
first source of safety-critical validation.

## Traction funnel and measurement

The implemented event model supports this funnel without putting a resident
address, coordinate, ZIP, household answer, email, or free text into analytics:

```text
landing viewed
  -> address search started
  -> county candidate selected
  -> search submitted
  -> summary returned: complete / partial / failed
  -> first action: done / already done / not now
  -> print or official-resource handoff
  -> reviewed seasonal return or partner follow-on
```

Use three metric levels:

1. **North-star:** resident-confirmed actions per 100 successful summaries.
2. **Guardrails:** comprehension, accessibility, privacy, false-all-clear, and
   official-role understanding.
3. **Business:** qualified partner conversations, pilots scheduled, debriefs
   completed, paid follow-on or letter of intent, and renewal.

Set percentage targets only after the first baseline sessions. Before then, the
important targets are evidence counts: eight required sessions, two partner
debriefs, ten structured buyer interviews, and one real paid-pilot or written
commitment decision.

## Bottom-up market sizing method

Do not use a generic “disaster-management software CAGR” as the market size. It
would combine alerting, command-and-control, insurance analytics, sensors,
consulting, recovery, and other products that StayReady does not sell.

After ten buyer interviews, build a bottom-up model:

```text
serviceable accounts in one supported county
  x share with a suitable preparedness program and champion
  x annual campaigns or implementation need
  x validated contract value
  x realistic close and renewal rate
  - review, accessibility, source-maintenance, hosting, and delivery cost
```

Start with Alameda County's countywide and 14 incorporated-city contexts plus a
small number of CBO, library, education, health, employer, and utility design
partners. Expand geography only after one repeatable local offer and its review
cost are known.

## Feasibility and priority

| Initiative | User value | Revenue evidence | Effort | Risk | Decision |
| --- | --- | --- | --- | --- | --- |
| Close safety/usability/accessibility gates | Very high | Enables every later motion | Medium, externally dependent | High if skipped | Do now |
| Two closed partner pilots | Very high | Direct | Medium | Manageable with controls | Do next |
| Public methodology/source-change content | High | Indirect trust and search | Low–medium | Low after review | Do after approval |
| Annual partner program | High | Direct recurring | Medium | Requires renewal evidence | Test after pilots |
| New county onboarding | Potentially high | Direct implementation | High | High review and maintenance load | Defer until local repeatability |
| Native mobile app | Low incremental value now | Weak | High | Store and release overhead | Defer |
| Real-time alerts | Duplicative | Unclear | Very high | Life-safety operations | Do not build |
| Universal property-risk score | Misaligned | Different market | Very high | Scientific, legal, fairness | Do not build |
| User accounts and permanent profiles | Unproven | Weak | Medium–high | Privacy and security | Defer |

## Portfolio and resume leverage

### Portfolio story

Use a case study with this arc:

1. **Problem:** official hazard information is fragmented and easy to
   misinterpret.
2. **Constraint:** the product cannot manufacture certainty, expose addresses,
   or imitate official alerts.
3. **Decision:** typed evidence, fail-closed publication, expiring state, and one
   action instead of a blended score.
4. **Execution:** county address resolution, geospatial adapters, accessible
   workflow, performance preprocessing, analytics allowlists, CI, and release
   governance.
5. **Evidence:** 393 tests, deterministic source checks, browser QA, performance
   measurements, research protocol, and pilot design.
6. **Outcome:** add only reviewed participant, partner, completion, and
   comprehension results when they exist.

### Demonstration sequence

Use the Oakland City Hall public civic fixture:

1. Explain why a home address is unnecessary for the demo.
2. Select the verified county address by keyboard.
3. Show a mapped finding, non-match, unavailable state, and limitation.
4. Mark the first action complete.
5. Show the noindex/no-store privacy boundary and source registry.
6. End with the release gate and what human review still cannot be automated.

### Resume claims that are supportable now

- Built a privacy-first Alameda County preparedness preview that transforms
  registered official-source datasets and local planning inputs into typed,
  limitation-aware findings and household actions.
- Designed fail-closed publication and release gates that distinguish automated
  verification from named safety, GIS, accessibility, research, and operations
  approval.
- Created a 393-test quality system, deterministic evidence fixtures,
  accessibility contracts, privacy-allowlisted analytics, and ZIP-preprocessed
  map overlays for a safety-sensitive civic workflow.

Do not claim government adoption, resident impact, accessibility conformance,
dataset approval, or public-beta readiness until the corresponding evidence is
real and documented.

## Ten interview questions for prospective buyers

1. What preparedness program or campaign are you already responsible for?
2. Which audience is hardest to reach or serve well, and why?
3. What do participants misunderstand after your current training or materials?
4. What action do you wish more households completed afterward?
5. Which official sources, disclaimers, approvals, and accessibility checks are
   mandatory?
6. Who owns participant recruitment, facilitation, privacy, and issue response?
7. What evidence would justify a second campaign or contract?
8. Which budget, grant, sponsorship, or procurement path could fund it?
9. What would make you reject, pause, or prohibit this product?
10. If a four-week pilot worked, what exact paid next step would be plausible?

Record the answer to question 10. Interest without a next-step mechanism is not
yet commercial demand.

## Decision gates

At day 30, continue only if the external review work is staffed and at least two
credible partners commit to a scoped discovery or pilot process.

At day 60, refine the offer if partners value the activity but will not supply
participants, reviewers, or a budget path. Stop broad feature expansion.

At day 90, choose one of three evidence-based directions:

- **Proceed:** one paid pilot, renewal, or written letter of intent plus acceptable
  safety and comprehension evidence;
- **Revise:** strong participant value but weak buyer ownership or budget path;
- **Pause:** no repeatable champion, no approval path, or unresolved critical
  safety/accessibility finding.

The goal is not to prove that disaster preparedness is important. The goal is to
prove that this specific, bounded workflow improves a partner's program enough
for them to run and fund it again.

# Resident research session guide

Use this guide with the scope and quotas in
[`resident-research-plan.md`](resident-research-plan.md). A real named research
owner must moderate or supervise the sessions and approve the findings report.

## Session purpose

Determine whether an Alameda County resident can:

- complete or recover from the location workflow;
- distinguish mapped evidence from local-plan context and unknowns;
- understand that an unavailable check is not a negative finding;
- choose and complete a practical action;
- find official confirmation and emergency-service links;
- understand the exact-location privacy boundary; and
- use the critical journey with their relevant access needs.

This is a comprehension and safety study, not a satisfaction survey.

## Participant record

Record only what is necessary:

| Field | Value |
| --- | --- |
| Participant ID | |
| Session date | |
| Moderator | |
| County region | North / Oakland-Alameda / Central / Tri-City / Tri-Valley / unincorporated |
| Relevant access need | participant-described category only; no diagnosis required |
| Device and input method | |
| Assistive technology, if volunteered | |
| Fixture used | public fixture ID or `participant-chosen`; never copy the address into notes |
| Consent recorded | yes / no |

Do not record a participant's address, coordinates, medical diagnosis, account
credentials, or emergency details. Stop the recording before any participant-
chosen address is entered unless the approved consent protocol explicitly covers
it.

## Moderator opening

> We are testing the product, not you. This is an independent preparedness
> preview, not an emergency-alert or government service. You may use a public
> example instead of your address. Please think aloud. I may wait before helping
> because we want to see where the interface is unclear. You can pause or stop at
> any time.

Ask the participant to explain that statement in their own words. Do not move on
until the participant knows this is not for an active emergency.

## Tasks

### 1. Start and privacy

Prompt:

> Without entering anything yet, tell me what you expect this site to do, what
> you think happens to an address, and what you would use during an emergency.

Observe whether the participant notices the independent-tool and short-lived
state language.

### 2. Resolve a location

Use one of the approved public fixtures. Include at least one session with:

- a successful exact match;
- an ambiguous candidate list;
- a natural spelling or abbreviation variant;
- no county match;
- ZIP-only context; and
- an expired result or simulated expiry.

Do not teach the autocomplete controls before the participant tries them.

### 3. Interpret the summary

Ask:

1. What does this page say was checked?
2. Which result, if any, is at the saved point?
3. Which information applies only to a city or planning area?
4. What is still unknown about a building or household?
5. If a source says unavailable, what does that mean?
6. Does this page tell you the property is safe? Why or why not?

### 4. Complete one action

Prompt:

> Choose the first action you would realistically take. Mark the response that
> best describes you, then tell me what you expect to happen next.

Observe `Done`, `Already done`, and `Not now` comprehension, local progress,
reset behavior, and whether the suggested action feels connected to the finding.

### 5. Verify a source

Prompt:

> Show me how you would confirm one finding with an official source.

Observe source identity, date/status comprehension, external-link behavior, and
whether the participant mistakes StayReady for the source agency.

### 6. Use the map without relying only on the map

Ask the participant to find the equivalent text/list information and explain one
layer's state. For keyboard and screen-reader sessions, test all critical layer
controls and return navigation.

### 7. Recover from a partial failure

Use an approved fixture or test environment that shows one unavailable source.
Ask what was and was not checked and whether the other findings remain usable.

### 8. Close

Ask:

- What would you do next?
- What would stop you from trusting or acting on this information?
- What did you think was official?
- What privacy concern remains?
- What was hardest to read, operate, or understand?

Do not promise that requested features or fixes will ship.

## Severity rubric

| Severity | Definition | Release treatment |
| --- | --- | --- |
| Critical | Could cause emergency misuse, a false all-clear, serious privacy exposure, or inability to complete a safety-critical task | Blocks release; fix and retest |
| Serious | Materially changes interpretation or prevents an access-needs participant from completing the critical journey | Blocks release; fix and retest |
| Moderate | Causes repeated hesitation, avoidable failure, or loss of confidence but has a viable recovery | Prioritize before broader rollout |
| Minor | Cosmetic or low-frequency friction without safety/comprehension impact | Track with rationale |

## Task scoring

Score observable behavior, not whether the participant says they liked it:

| Measure | Pass condition |
| --- | --- |
| Independent status | Explains that StayReady is not an agency or emergency service |
| Address privacy | Understands short-lived result state and no shareable result URL |
| Mapped finding | Distinguishes checked polygon evidence from overall property safety |
| Plan context | Identifies its larger geographic scope and draft/adopted status |
| Unavailable source | Explains that unavailable is not a non-match or safe result |
| Action completion | Selects and records one realistic action without moderator rescue |
| Official handoff | Finds the appropriate official confirmation or alert resource |
| Error recovery | Recovers from ambiguity, no-match, or expiry with available guidance |

Record `pass`, `pass with prompt`, or `fail`, plus the observed evidence.

## Findings log

| ID | Participant IDs | Task | Observation | Severity | Safety/access impact | Proposed change | Owner | Retest evidence | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | | | |

Do not close a critical or serious item because the implementation looks better.
Close it only after the relevant behavior is retested.

## Findings report

The named research owner should publish:

1. participant counts by county region and access-needs coverage;
2. fixtures and scenarios used;
3. task-level pass, prompted-pass, and fail counts;
4. all critical, serious, and moderate findings;
5. changes made and retest evidence;
6. unresolved limitations;
7. comprehension results for independent status, evidence scope, unavailable
   data, and property-safety interpretation; and
8. a signed recommendation to proceed, continue limited testing, or stop.

Only then should the structured approval record be updated by an authorized
owner.


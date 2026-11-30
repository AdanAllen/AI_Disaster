# StayReady Security Notes

## Current Posture

StayReady is a public Flask application with no accounts, payments, uploads, admin
dashboard, or user-owned database records. This file documents controls that were
reviewed; it is not a claim that the application is secure or vulnerability-free.

The app validates public inputs, rate-limits expensive geocoding/map endpoints,
uses allowlisted outbound service hosts, applies baseline browser security
headers, and returns generic public errors. Official-data failures must remain
unknown, unavailable, or not checked and must never become reassuring results.

## Data Handling

StayReady currently stores official public source data in repository files and
may read public official-data tables from Supabase. When configured, the
optional submission backend stores form contact details and explicit signup
consent in private tables. Address checks and household selections use
short-lived state independent of the submission database.

The signed Flask cookie contains only a random result token and non-sensitive
one-time error text. Raw addresses, coordinates, optional household selections,
and profile choices are held in a short-lived Redis-compatible cache on
deployed services and expire after 30 minutes of inactivity. StayReady does not request medical/access free text.
The cookie is HttpOnly, SameSite=Lax, and Secure in production.

Address matching uses the official Alameda County Address Points service first.
An authenticated ArcGIS World Geocoding request is permitted only as a fallback,
and its coordinates are still validated against official county boundaries.
Official GIS services may receive a coordinate for a mapped-data query.
Browser autocomplete uses a CSRF-protected POST. Legacy GET suggestions
remain for compatibility, and hosting access-log redaction requires an operator
check. External geocoders, GIS services, and the basemap provider apply their
own logging policies.

## Secrets

Local development uses an untracked `.env`. Render must define a random
`FLASK_SECRET_KEY` of at least 32 characters. Store `SUPABASE_SECRET_KEY`
only as a server-side environment secret. Keep it out of browser JavaScript,
repository files, logs, and health responses.

## Rate Limits

- Address suggestions: 30 requests per minute per apparent client IP.
- Address confirmation: 20 requests per minute per apparent client IP.
- Flood map filtering: 20 requests per minute per apparent client IP.
- CGS remote map layers: 20 requests per minute per apparent client IP.
- USGS live earthquake feed: 20 requests per minute per apparent client IP.

Production and staging use the managed Redis-compatible store for shared rate
limits, temporary location state, response caches, and circuit-breaker state.
The filesystem cache is a development fallback. During a runtime Redis
outage the limiter temporarily falls back to per-process limits, and readiness
returns HTTP 503.

## Supabase

Supabase is optional for assessments. The official-data reader can use the anon
role to select approved public tables. The server-side forms use a secret key.
Keep RLS enabled and anon and authenticated grants revoked on
`email_interests` and `feedback_submissions`. Operators must enforce retention
and deletion requests before enabling intake.

## Vulnerability Reports

Do not include real addresses, credentials, medical details, or exploit data in
a public issue. Send a private report to the repository owner with the affected
route, reproduction steps using fake data, and expected impact. Add a dedicated
security contact before public launch.

## Pre-Launch Checklist

- Rotate any credential that was ever pasted into chat, screenshots, or commits.
- Enable GitHub secret scanning, Dependabot alerts, and branch protection.
- Confirm Render uses HTTPS, `FLASK_ENV=production`, and a generated secret.
- Confirm Render logs do not include request bodies or full query strings.
- Put Cloudflare rate limiting/WAF rules in front of geocode and map APIs.
- Review Cloudflare proxy-header handling before trusting client IP limits.
- Re-run `pip-audit`, tests, and a manual browser check after dependency updates.
- Verify Supabase RLS and anon policies directly in the dashboard.
- Enable Supabase backups or point-in-time recovery appropriate to the plan.
- Configure uptime/error monitoring without collecting full addresses.
- Review CSP deployment separately; current CDN and inline template assets need
  nonce/hash work before a strict policy can be enabled safely.
- Document backup/restore for official source records and dataset provenance.
- Confirm all unavailable data still fails as unknown/unavailable, never safe.

## Deferred Items

A strict Content-Security-Policy, automated security
alerts, restore drills, and formal penetration testing require deployment
configuration or external services. Authentication, authorization, tenant
isolation, password reset, JWT, webhooks, and payments are not applicable until
those features exist and must receive a new threat review before implementation.

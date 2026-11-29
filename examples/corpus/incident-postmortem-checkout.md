# Incident Postmortem: 2026-10-14 Checkout Outage (SEV-1)

## Summary
On 2026-10-14 at 14:02 UTC, checkout success rate dropped to 12% for 47 minutes. Root cause: a bad deploy of api-gateway v2.31.0 introduced a circuit-breaker misconfiguration that throttled all downstream calls to payment-service.

## Timeline
- 14:02 — PagerDuty alert: checkout error rate > 50%
- 14:05 — Incident declared SEV-1, incident-commander assigned
- 14:20 — api-gateway v2.31.0 identified as suspect; rollback initiated
- 14:49 — v2.30.4 restored; error rate normal

## Root cause
The circuit-breaker config in api-gateway v2.31.0 set failureThreshold=1 with a 60s sleep window, so a single transient postgres-primary timeout opened the breaker for all payment-service traffic.

## Action items
1. Add canary deploys for api-gateway changes (owner: platform-sre)
2. Circuit-breaker config must be validated in CI (owner: app-team)
3. Add synthetic checkout probe alerting on p99 latency (owner: observability)

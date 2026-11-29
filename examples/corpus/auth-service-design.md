# Auth Service Design

## Overview
The auth-service issues and validates JWT tokens for all customer-facing APIs. It is managed by the security team and integrates with oauth-provider for social login and the user-db for credential verification.

## Token lifecycle
Access tokens expire after 15 minutes. Refresh tokens expire after 30 days and rotate on every use. Revoked tokens are checked against redis-token-blacklist with a 5-minute TTL cache.

## Failure modes
- **token expired**: normal client behavior — clients must refresh via /v1/auth/refresh.
- **redis-token-blacklist unreachable**: auth-service falls back to JWT signature validation only; log a WARN and page security-team if sustained.
- **oauth-provider outage**: social logins fail but password login continues; show degraded banner.

## Security notes
Never log raw tokens. All auth endpoints are rate-limited to 100 req/min per IP.

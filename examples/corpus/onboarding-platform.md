# Onboarding: Platform Services

## Welcome
This guide orients new engineers to the core platform services and who owns them.

## Service catalog
- **api-gateway** — single ingress for all external traffic; owned by platform-sre; routes to backend services via grpc internally.
- **payment-service** — payments team; depends on postgres-primary and kafka-orders.
- **auth-service** — security team; issues JWTs, integrates with oauth-provider and user-db.
- **ledger-worker** — consumes kafka-orders and posts settlements to ledger-db.
- **notification-service** — sends email/sms via sendgrid-api and sns; owned by growth-team.

## First week checklist
1. Get VPN + kubectl access via platform-request.
2. Read the auth-service design doc before touching any login flow.
3. Shadow the payments on-call rotation.
4. Set up your dev environment with docker-compose-local.

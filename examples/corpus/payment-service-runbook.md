# Payment Service Runbook

## Overview
The payment-service handles checkout, refunds, and payout orchestration. It is owned by the payments team and runs on ECS behind the api-gateway. It depends on postgres-primary for transaction state and kafka-orders for async settlement.

## Architecture
Payment-service exposes REST endpoints under /v1/payments. It writes to postgres-primary synchronously and publishes settlement events to kafka-orders. The ledger-worker consumes kafka-orders and posts to the ledger database.

## Common failures
- **Connection refused on postgres-primary**: check RDS failover state and the connection pool (max 50).
- **kafka-orders consumer lag**: scale ledger-worker tasks; check for poison messages in the dead-letter queue.
- **Payout delays**: verify the bank-file-generator cron ran; check S3 bucket payouts-export for the daily file.

## On-call
Primary: payments-team. Escalate to platform-sre for RDS or kafka issues.

# Kafka Orders Pipeline Guide

## Overview
kafka-orders is the event backbone for payment settlement. Topics: orders.created, payments.settled, refunds.issued. All topics have 12 partitions and 7-day retention.

## Producers and consumers
- payment-service produces orders.created and payments.settled.
- ledger-worker consumes payments.settled and writes to ledger-db.
- analytics-pipeline consumes orders.created for the data warehouse.

## Operational runbook
- **Consumer lag alert**: check ledger-worker task count first; then check for poison messages.
- **DLQ procedure**: inspect dead-letter queue messages, fix root cause, replay via kafka-replay-tool.
- **Partition skew**: order events are keyed by order_id; check for hot keys during flash sales.

## Capacity
Cluster runs 3 brokers (m5.large). If broker CPU > 70% sustained, page platform-sre.

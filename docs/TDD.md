# TDD — Hybrid RAG Engine

## 1. Test Strategy

- **Unit**: embedder determinism/normalization, cosine, chunker structure
- **Integration**: index fixture corpus → verify stats → query each arm → fusion ranking
- **Fixture**: 5-doc corpus in `examples/corpus/` covering services, incidents, pipelines, onboarding
- Module-scoped fixture builds the index once per test session

## 2. Test Cases

### Embedder (`embed.py`)

| ID | Check | Expected |
|---|---|---|
| TC-E1 | `embed()` twice on same text | identical vectors |
| TC-E2 | vector L2 norm | ≈1.0 |
| TC-E3 | `cosine(v,v)` | ≈1.0 |

### Chunker (`chunker.py`)

| ID | Check | Expected |
|---|---|---|
| TC-H1 | 300-word doc, size=120/overlap=20 | ≥2 chunks |
| TC-H2 | chunk_ids | `doc#cNNN` sequential |
| TC-H3 | heading propagation | `# Title` → chunks[0].heading == "Title" |

### Store/Index

| ID | Check | Expected |
|---|---|---|
| TC-I1 | index 5 corpus files | docs=5, chunks≥15 |
| TC-I2 | graph stats | entities>0, edges>0 |
| TC-I3 | re-index same file | chunk count unchanged (idempotent) |

### Retrieval arms

| ID | Query | Expected |
|---|---|---|
| TC-R1 | "kafka-orders consumer lag" | bm25 arm non-empty, contains kafka chunk |
| TC-R2 | "payment settlement pipeline" | vector arm ≥3 results |
| TC-R3 | "db connection pool exhausted" | semantic arm non-empty (synonym expansion) |
| TC-R4 | "payment-service kafka-orders" | graph arm non-empty (entity neighbors) |

### End-to-end

| ID | Query | Expected |
|---|---|---|
| TC-Q1 | "checkout outage incident postmortem" | top-1 result doc_id contains "postmortem" |
| TC-Q2 | "auth token expiry" | results all have chunk_id, doc_title, text |
| TC-Q3 | "" (empty) | results == [] |

### Answer & eval

| ID | Scenario | Expected |
|---|---|---|
| TC-A1 | `synthesize()` on real results | answer ≤ ~650 chars, citations mirror results |
| TC-A2 | `synthesize()` on empty results | answer=None, note explains |
| TC-EV1 | `evaluate()` on examples/golden.json (5 cases) | hit_rate=1.0, mean_recall=1.0 |
| TC-EV2 | nonsense query vs corpus | hit_rate=0.0, per_case.hit=False |
| TC-EV3 | metrics dict shape | cases/top_k/hit_rate/mean_recall/per_case keys |

### Learned expansion / communities / explain

| ID | Scenario | Expected |
|---|---|---|
| TC-X1 | TermExpander on scratch chunks | associations learned; stopwords excluded |
| TC-X2 | `expander.expand("settlement")` on corpus | >1 token (learned associates) |
| TC-X3 | graph stats | communities >0 and ≤ entities |
| TC-X4 | `graph.explain("payment-service kafka-orders")` | query_entities, neighbors, edges populated |
| TC-X5 | `search(explain=True)` | each result has arm_ranks for all 4 arms |
| TC-X6 | `search(explain=False)` | no arm_ranks key |

## 3. Input → Output Examples

### Index

**Input:** `examples/corpus/` — 5 markdown docs (payment runbook, auth design, incident postmortem, onboarding, kafka pipeline)

**Output:**
```
indexed auth-service-design.md: 4 chunks
indexed incident-postmortem-checkout.md: 4 chunks
indexed kafka-orders-pipeline.md: 4 chunks
indexed onboarding-platform.md: 3 chunks
indexed payment-service-runbook.md: 4 chunks
total: 19 chunks | stats: {docs: 5, chunks: 19}, graph: {entities: 25, edges: 114}
```

### Query — incident lookup

**Input:** `hybrag query "why did checkout fail outage incident"`

**Output (excerpt):**
```
vector   : onboarding#c000, payment-runbook#c001, postmortem#c001
bm25     : postmortem#c001, auth#c002, postmortem#c003
semantic : postmortem#c001, auth#c002, runbook#c003
graph    : (empty — no entity match)

[1] incident postmortem checkout › Timeline (score 0.0454)
    Timeline - 14:02 — PagerDuty alert: checkout error rate > 50% ...
[2] incident postmortem checkout › Action items (score 0.0433)
```

### Query — relationship lookup

**Input:** `hybrag query "payment-service kafka consumer lag"`

**Output (excerpt):**
```
graph    : payment-service-runbook#c001, onboarding#c001, runbook#c000
[1] payment service runbook › Architecture (score 0.0636)
    ...publishes settlement events to kafka-orders. The ledger-worker consumes...
```

## 4. Coverage Targets

| Module | Target |
|---|---|
| embed.py | 100% |
| chunker.py | ≥90% |
| store.py | exercised via index tests |
| graph.py | entity extraction + expand covered |
| search.py | all 4 arms + fusion + empty query |

## 5. Execution

```bash
PYTHONPATH=src pytest tests/ -v
PYTHONPATH=src python3 -m hybrag index examples/corpus --db /tmp/r.db
PYTHONPATH=src python3 -m hybrag query "question" --db /tmp/r.db
```

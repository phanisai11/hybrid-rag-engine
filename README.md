# hybrid-rag-engine

A from-scratch **hybrid retrieval engine** — dense vector + BM25 + semantic expansion + GraphRAG, fused with Reciprocal Rank Fusion. Stdlib-only Python; every result carries citations and per-arm explainability.

Built as an FDE portfolio project demonstrating production RAG architecture without managed-service dependencies.

## The four arms

| Arm | What it catches | Implementation |
|---|---|---|
| **Vector** | Semantic paraphrases | HashEmbedder → 256-dim cosine (pluggable for real models) |
| **BM25** | Exact terms, IDs, error strings | SQLite FTS5 `bm25()` |
| **Semantic** | Vocabulary mismatch | Synonym-expanded FTS |
| **GraphRAG** | Relationship questions | Entity/relation graph, 1-hop expansion |

Fusion: RRF `Σ w/(60+rank)` — every arm contributes, none dominates.

## Quickstart

```bash
PYTHONPATH=src python3 -m hybrag index examples/corpus --db rag.db
PYTHONPATH=src python3 -m hybrag query "why did checkout fail" --db rag.db
PYTHONPATH=src python3 -m hybrag answer "payment postgres connection refused" --db rag.db
PYTHONPATH=src python3 -m hybrag eval examples/golden.json --db rag.db   # recall@k
PYTHONPATH=src python3 -m hybrag stats --db rag.db
```

## Example

```
Q: payment-service kafka consumer lag
  graph    : payment-service-runbook#c001, onboarding#c001, runbook#c000
[1] payment service runbook › Architecture (score 0.0636)
    ...publishes settlement events to kafka-orders. The ledger-worker
    consumes kafka-orders and posts to the ledger database...
```

## Repo layout

```
├── docs/            BRD.md · PRD.md · TDD.md
├── src/hybrag/
│   ├── chunker.py   markdown-aware chunking
│   ├── embed.py     HashEmbedder + cosine (pluggable)
│   ├── store.py     sqlite + FTS5 + JSON vectors
│   ├── graph.py     KG builder + query-time expansion
│   ├── search.py    4 arms + RRF fusion
│   ├── answer.py    extractive answer + citations
│   ├── eval.py      golden-set recall@k
│   └── cli.py       index/query/answer/eval/stats
├── tests/test_hybrag.py   (17 tests)
└── examples/corpus/       5-doc platform corpus
```

## Tests

```bash
PYTHONPATH=src pytest tests/ -v    # 17 tests
```

## Production mapping

| Demo piece | Production equivalent |
|---|---|
| HashEmbedder | sentence-transformers / Titan / Cohere Embed |
| SQLite + FTS5 | pgvector + tsvector / OpenSearch / AOSS |
| SYNONYMS map | learned synonyms / LLM query expansion |
| kg_entities/kg_edges | Neptune / Neo4j / Aurora relational graph |
| RRF fusion | same — industry-standard fusion |

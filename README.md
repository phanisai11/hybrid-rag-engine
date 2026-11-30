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
PYTHONPATH=src python3 -m hybrag explain "kafka consumer lag" --db rag.db  # per-arm ranks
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
│   ├── expand.py    corpus-learned term associations (semantic arm)
│   └── cli.py       index/query/answer/eval/explain/stats
├── tests/test_hybrag.py   (25 tests)
└── examples/corpus/       5-doc platform corpus
```

## Tests

```bash
PYTHONPATH=src pytest tests/ -v    # 25 tests
```

## Production mapping

| Demo piece | Production equivalent |
|---|---|
| HashEmbedder | sentence-transformers / Titan / Cohere Embed |
| SQLite + FTS5 | **Pinecone** (vector arm) + pgvector + tsvector / OpenSearch / AOSS (BM25 arm) |
| SYNONYMS map | learned synonyms / LLM query expansion (+ corpus-learned `expansions` table) |
| kg_entities/kg_edges/kg_communities | Neptune / Neo4j / Aurora relational graph |
| RRF fusion | same — industry-standard fusion |

## Deeper retrieval mechanics

- **Semantic arm v2**: static `SYNONYMS` + *corpus-learned* associations — `expand.py` mines chunk co-occurrence (P(b|a) ≥ 0.25, stopword-filtered, top-4/term) into an `expansions` table, rebuilt lazily on index change. Covers jargon synonyms can't ("settlement"→"ledger-worker").
- **Graph communities**: union-find over `kg_edges` (explicit relations + repeated co-occurrence ≥0.4) partitions the KG into communities; the graph arm expands query entities through 1-hop neighbors *and* same-community entities.
- **Coverage rerank**: after RRF, candidates get `score × (1 + query-token coverage)` — literal term matches break fusion ties.
- **`explain`**: per-result `arm_ranks` shows exactly which arm ranked each chunk where — full retrieval explainability.

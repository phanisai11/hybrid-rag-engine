# BRD — Hybrid RAG Engine

## 1. Business Problem

Organizations sit on thousands of internal documents — runbooks, postmortems, design docs, onboarding guides. When an engineer or an AI assistant needs an answer, single-strategy retrieval fails in predictable ways:

- **Keyword search (BM25)** misses questions phrased differently than the doc ("db down" vs "database unavailable").
- **Vector search** misses exact identifiers (service names, error codes, ticket IDs).
- **Neither** exploits relationships — "what depends on kafka-orders?" requires knowing the graph, not just text similarity.

The result: hallucinated answers, missed runbooks during incidents, and engineers re-asking questions the docs already answer.

## 2. Business Objectives

| ID | Objective | Measure |
|---|---|---|
| BO-1 | Demonstrate production-shaped hybrid retrieval (vector + sparse + semantic + graph) | All four arms contribute to fused ranking |
| BO-2 | Top-1 answer relevance on a curated query set | ≥80% of test queries return the intended doc in top-3 |
| BO-3 | Explainable retrieval — every result carries its arm scores | Result JSON + `explain` command show per-arm ranks and graph neighborhoods |
| BO-4 | Zero external dependencies — runs anywhere Python runs | Stdlib only |
| BO-5 | Measurable retrieval quality | Golden-set eval reports hit-rate and recall@k |

## 3. Stakeholders

| Stakeholder | Interest |
|---|---|
| ML/platform engineers | Reference architecture for hybrid retrieval they can productionize |
| Engineering managers | Evidence of RAG depth for FDE/ML role demonstrations |
| SRE/on-call | Faster answers during incidents via runbook retrieval |

## 4. Scope

**In scope:**
- Markdown-aware chunking with heading context
- Four retrieval arms: dense vector (hash embedder), BM25 (SQLite FTS5), semantic expansion (static synonyms + corpus-learned associations), GraphRAG entity graph with community detection
- Reciprocal Rank Fusion + coverage rerank
- Citation-bearing results (chunk_id, doc, heading, text)
- Extractive answer synthesis with citations
- Golden-set evaluation (hit-rate, recall@k)
- Retrieval explainability (per-arm ranks, graph entities/edges/communities)
- CLI: `index`, `query`, `answer`, `eval`, `explain`, `stats`

**Out of scope (v1):**
- Real embedding models (interface is pluggable — HashEmbedder is a stand-in)
- LLM answer generation (extractive synthesis only — generation is a separate concern)
- Distributed/vector DB (SQLite is the store; pgvector/AOSS swap is documented)
- Incremental indexing/webhooks

## 5. Success Criteria

1. `hybrag index examples/corpus` → 19 chunks, 25 entities, 114 edges, 22 communities.
2. Query "why did checkout fail" → incident postmortem in top-3.
3. Query "payment-service kafka consumer lag" → payment runbook + kafka guide top-ranked, graph arm non-empty.
4. `hybrag eval examples/golden.json` → hit_rate 1.0, mean_recall 1.0 on the 5-doc corpus.
5. `hybrag explain "kafka consumer lag"` → shows query entities, neighbors, community members, per-arm ranks.
6. All 25 tests pass; re-indexing is idempotent.

## 6. Risks

| Risk | Mitigation |
|---|---|
| Hash embedder ≠ real semantics | Documented as pluggable stand-in; `embed()` interface matches real models |
| Synonym map is manual | Static map is fallback; corpus-learned `expansions` table covers jargon; production swaps in learned synonyms/LLM expansion |
| Graph quality depends on corpus style | Entity extraction tuned for tech docs; communities degrade gracefully on sparse graphs; works best on capitalized service names + keywords |
| Hash embedder ≠ production embeddings | `embed()` interface is pluggable; production target is a real model (e.g., BGE/Titan) with Pinecone as the vector store |

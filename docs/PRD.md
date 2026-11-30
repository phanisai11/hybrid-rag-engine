# PRD — Hybrid RAG Engine

## 1. Overview

A from-scratch hybrid retrieval engine demonstrating the four-arm pattern used in production RAG: **dense vector** (semantic similarity), **BM25** (exact terms), **semantic expansion** (synonym-aware), and **GraphRAG** (entity-relationship graph). Results fuse via Reciprocal Rank Fusion.

## 2. Architecture

```
corpus/*.md ──► chunker ──► chunks[] ──┬─► store.chunks + chunks_fts (BM25)
                                      ├─► store.chunks.vector (JSON, cosine arm)
                                      ├─► graph.kg_entities/kg_edges/kg_communities
                                      └─► expand.expansions (learned terms)

query ──► 4 arms in parallel ──► RRF fusion ──► coverage rerank ──► cited results
                                                            │
answer ──► synthesize(top chunk + citations)          eval ──► golden recall@k
explain ──► per-arm ranks + graph neighborhood
```

### Modules

| Module | Responsibility |
|---|---|
| `chunker.py` | Markdown section-aware chunking (~120 words, 20 overlap), heading-prefixed chunks |
| `embed.py` | `HashEmbedder` — deterministic 256-dim signed feature hashing; `cosine()` |
| `store.py` | SQLite: `docs`, `chunks` (with JSON vector), `chunks_fts` (FTS5 porter) |
| `graph.py` | `GraphBuilder` — entity extraction (capitalized phrases, hyphenated IDs, tech keywords), co-occurrence + explicit relation edges; `expand()` 1-hop walk, `build_communities()` union-find partitions, `community_expand()`, `explain()` |
| `expand.py` | `TermExpander` — corpus-learned term associations (co-occurrence conditional probability, stopword-filtered) persisted in `expansions` table |
| `search.py` | `HybridSearch` — 4 arms + `_rrf()` fusion + `search()`/`index_file()` |
| `answer.py` | `synthesize()` — extractive answer + citations over fused results |
| `eval.py` | `evaluate()` — golden-set recall@k / hit-rate metrics |
| `cli.py` | `hybrag index|query|answer|eval|explain|stats` |

## 3. Retrieval Arms

| Arm | Mechanism | Catches |
|---|---|---|
| vector | cosine(qvec, chunk_vec) top-20 | semantic paraphrases |
| bm25 | FTS5 `bm25()` on OR-ed quoted tokens | exact terms, IDs, error strings |
| semantic | FTS over static SYNONYMS + corpus-learned associations | vocabulary mismatch + corpus jargon |
| graph | query entities → 1-hop neighbors + same-community entities → chunk entity-hit ratio | relationship questions ("what depends on X") |

Fusion: `score(c) = Σ_arm weight_arm / (60 + rank_arm(c))`, weights vector=1.0, bm25=1.0, semantic=0.8, graph=1.2.
Rerank: `final = fused × (1 + |query_tokens ∩ chunk_tokens| / |query_tokens|)` over top-3k candidates.

## 4. Functional Requirements

| ID | Requirement |
|---|---|
| FR-1 | Index `.md`/`.txt` files recursively into chunked, embedded, FTS-indexed store |
| FR-2 | Re-indexing a doc is idempotent (delete old chunks first) |
| FR-3 | Build KG incrementally per index operation |
| FR-4 | `search()` returns top-k results with chunk_id, doc_id, doc_title, heading, text snippet, fused score |
| FR-5 | Response includes per-arm hit lists for explainability |
| FR-6 | Empty/whitespace query → empty results, no crash |
| FR-7 | Graph arm degrades gracefully (empty when no entity match) |
| FR-8 | `answer` synthesizes a cited extractive response; empty retrieval → explicit no-answer |
| FR-9 | `eval` scores retrieval against a labeled golden set (hit-rate, mean recall@k) |
| FR-10 | `explain` returns per-arm ranks per result + graph entities/neighbors/communities used |
| FR-11 | Semantic arm combines static synonyms with corpus-learned associations |
| FR-12 | Graph arm expands via 1-hop neighbors and community co-members |

## 5. Data Model

```sql
docs(doc_id PK, title, path, indexed_at)
chunks(chunk_id PK, doc_id, doc_title, ordinal, heading, text, vector JSON)
chunks_fts(chunk_id UNINDEXED, doc_id, doc_title, heading, text)  -- FTS5 porter
kg_entities(entity PK, kind, chunk_count)
kg_edges(src, dst, rel, weight, PK(src,dst,rel))
kg_communities(entity PK, community)          -- union-find partitions
expansions(term PK, related JSON, score)      -- learned term associations
```

## 6. Non-Functional

- **NFR-1**: stdlib only (sqlite3, json, re, hashlib, math)
- **NFR-2**: 20-chunk corpus indexes in <1s; queries <100ms
- **NFR-3**: deterministic — HashEmbedder is seeded hashing, no randomness
- **NFR-4**: pluggable embedder — swap `HashEmbedder.embed()` for sentence-transformers/Titan without touching arms
- **NFR-5**: pluggable vector store — `store.chunks.vector` (JSON+cosine) swaps for Pinecone (or pgvector/AOSS) behind the same `all_vectors()`/`add_chunk()` interface

## 7. CLI

```bash
PYTHONPATH=src python3 -m hybrag index examples/corpus --db rag.db
PYTHONPATH=src python3 -m hybrag query "why did checkout fail" --db rag.db
PYTHONPATH=src python3 -m hybrag answer "payment postgres connection refused" --db rag.db
PYTHONPATH=src python3 -m hybrag eval examples/golden.json --db rag.db
PYTHONPATH=src python3 -m hybrag explain "kafka consumer lag" --db rag.db
PYTHONPATH=src python3 -m hybrag stats --db rag.db
```

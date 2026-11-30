"""Hybrid retrieval: vector + BM25 + semantic-synonym + GraphRAG arms,
fused with Reciprocal Rank Fusion (RRF), then a light rerank."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .embed import HashEmbedder, cosine
from .expand import TermExpander, _tokens
from .graph import GraphBuilder
from .store import Store

# Domain synonym map — the "semantic" arm's expansion layer.
# (Swap/extend per corpus; a real deployment uses an embedding model or LLM.)
SYNONYMS = {
    "db": ["database", "postgres", "rds", "sql"],
    "database": ["db", "postgres", "sql"],
    "api": ["endpoint", "rest", "grpc", "service"],
    "auth": ["authentication", "login", "oauth", "jwt", "token"],
    "deploy": ["release", "rollout", "ship", "ci/cd"],
    "latency": ["slow", "p99", "response time", "timeout"],
    "error": ["failure", "exception", "bug", "crash"],
    "cache": ["redis", "memcached", "cdn"],
    "queue": ["kafka", "sqs", "pubsub", "backlog"],
    "incident": ["outage", "postmortem", "sev", "escalation"],
}
class HybridSearch:
    def __init__(self, db_path: str | Path):
        self.store = Store(db_path)
        self.db_path = str(db_path)
        self.embedder = HashEmbedder()
        self.graph = GraphBuilder(db_path)
        self.expander = TermExpander(self.store.conn)
        self._expander_dirty = True

    # -- arms ------------------------------------------------------------
    def _vector_arm(self, qvec, limit=20):
        scored = []
        for cid, vec in self.store.all_vectors():
            scored.append((cid, cosine(qvec, vec)))
        scored.sort(key=lambda x: -x[1])
        return scored[:limit]

    def _bm25_arm(self, query, limit=20):
        # FTS5 ANDs bare terms → too strict; OR the tokens instead
        terms = " OR ".join(f'"{t}"' for t in _tokens(query))
        return self.store.fts_search(terms or query, limit)

    def _ensure_expander(self):
        if self._expander_dirty:
            rows = self.store.conn.execute(
                "SELECT chunk_id, text FROM chunks").fetchall()
            self.expander.build(
                [{"chunk_id": c, "text": t} for c, t in rows])
            self._expander_dirty = False

    def _semantic_arm(self, query, limit=20):
        """Expanded FTS — static synonyms + corpus-learned associations."""
        self._ensure_expander()
        expanded = set(_tokens(query))
        for t in list(expanded):
            expanded.update(SYNONYMS.get(t, []))
        expanded.update(self.expander.expand(query))
        q = " OR ".join(f'"{t}"' for t in sorted(expanded)[:16])
        return self.store.fts_search(q, limit)

    def _graph_arm(self, query, limit=20):
        """Boost chunks containing entities related to query entities —
        1-hop neighbors plus same-community entities."""
        rel = self.graph.expand(query)
        rel |= self.graph.community_expand(query)
        if not rel:
            return []
        qmarks = ",".join("?" * len(rel))
        # crude entity match: chunk text contains entity string
        rows = self.store.conn.execute(
            f"SELECT chunk_id, text FROM chunks").fetchall()
        scored = []
        for cid, text in rows:
            tl = text.lower()
            hits = sum(1 for e in rel if e in tl)
            if hits:
                scored.append((cid, hits / max(1, len(rel))))
        scored.sort(key=lambda x: -x[1])
        return scored[:limit]

    # -- fusion ------------------------------------------------------------
    @staticmethod
    def _rrf(arms: dict[str, list[tuple[str, float]]], k=60) -> dict[str, float]:
        scores: dict[str, float] = defaultdict(float)
        weights = {"vector": 1.0, "bm25": 1.0, "semantic": 0.8, "graph": 1.2}
        for arm, ranked in arms.items():
            for rank, (cid, _s) in enumerate(ranked):
                scores[cid] += weights.get(arm, 1.0) / (k + rank + 1)
        return dict(scores)

    def search(self, query: str, top_k: int = 5,
               explain: bool = False) -> dict:
        if not query or not query.strip():
            return {"query": query, "arms": {}, "results": []}
        qvec = self.embedder.embed(query)
        arms = {
            "vector": self._vector_arm(qvec),
            "bm25": self._bm25_arm(query),
            "semantic": self._semantic_arm(query),
            "graph": self._graph_arm(query),
        }
        fused = self._rrf(arms)
        # coverage rerank: exact query-token overlap breaks RRF ties toward
        # chunks that literally contain the asked-about terms
        q_toks = _tokens(query)
        candidates = sorted(fused.items(), key=lambda x: -x[1])[:top_k * 3]
        texts_all = self.store.chunk_texts([c for c, _ in candidates])
        reranked = []
        for cid, s in candidates:
            c_toks = _tokens(texts_all.get(cid, {}).get("text", ""))
            coverage = len(q_toks & c_toks) / max(1, len(q_toks))
            reranked.append((cid, s * (1.0 + coverage)))
        reranked.sort(key=lambda x: -x[1])
        ranked = reranked[:top_k]
        texts = self.store.chunk_texts([c for c, _ in ranked])
        arm_ranks = self._arm_ranks(arms) if explain else None
        results = []
        for cid, s in ranked:
            if cid not in texts:
                continue
            r = {"chunk_id": cid, "score": round(s, 4),
                 "doc_id": texts[cid]["doc_id"],
                 "doc_title": texts[cid]["doc_title"],
                 "heading": texts[cid]["heading"],
                 "text": texts[cid]["text"][:400]}
            if explain:
                r["arm_ranks"] = {a: (arm_ranks[a].get(cid) or {}).get("rank")
                                  for a in arms}
            results.append(r)
        return {
            "query": query,
            "arms": {a: [c for c, _ in v[:5]] for a, v in arms.items()},
            "results": results,
        }

    @staticmethod
    def _arm_ranks(arms: dict) -> dict:
        """chunk_id -> {rank, score} per arm, for explain output."""
        out = {}
        for arm, ranked in arms.items():
            out[arm] = {cid: {"rank": i + 1, "score": round(s, 4)}
                        for i, (cid, s) in enumerate(ranked)}
        return out

    def index_file(self, path: str | Path, doc_id: str | None = None):
        from .chunker import chunk_document
        p = Path(path)
        doc_id = doc_id or p.stem
        title = p.stem.replace("-", " ").replace("_", " ")
        self.store.delete_doc_chunks(doc_id)
        chunks = chunk_document(doc_id, title, p.read_text(errors="replace"))
        emb = self.embedder
        for ch in chunks:
            self.store.add_chunk(ch, emb.embed(ch.text))
        self.store.upsert_doc(doc_id, title, str(p))
        self.store.commit()
        self.graph.build([
            {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text}
            for c in chunks])
        self.graph.build_communities()
        self._expander_dirty = True
        return len(chunks)

    def stats(self):
        return {"store": self.store.stats(), "graph": self.graph.stats()}

    def close(self):
        self.store.close()
        self.graph.close()

"""GraphRAG arm: entity/relation graph built from the corpus.

Entities = capitalized phrases + domain keywords found in chunks.
Edges   = co-occurrence within a chunk + explicit relations
          ("X depends on Y", "X owned by Y", "X calls Y").

Query-time: extract query entities → expand to neighbors → boost chunks
containing graph-related entities. This is the "graph" arm of hybrid RAG.
"""
from __future__ import annotations

import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

_CAP = re.compile(r"\b([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3})\b")
_KEYWORDS = re.compile(
    r"\b([a-z][a-z0-9]+(?:-[a-z0-9]+)+)\b|"          # hyphenated ids: auth-service
    r"\b(api|db|database|cache|queue|worker|gateway|lambda|k8s|docker|"
    r"postgres|redis|kafka|grpc|rest|oauth|jwt|tls|dns|cdn|lb)\b", re.I)
_REL = re.compile(
    r"([A-Za-z][\w-]*)\s+(depends on|calls|owned by|managed by|integrates with|"
    r"reads from|writes to|blocks)\s+([A-Za-z][\w-]*)", re.I)

STOP = {"The", "This", "That", "With", "From", "When", "If", "For", "And",
        "But", "Not", "You", "Your", "Our", "We", "They", "It", "Its",
        "Chapter", "Section", "Figure", "Table", "Note", "Example"}


class GraphBuilder:
    def __init__(self, db_path: str | Path):
        self.conn = sqlite3.connect(str(db_path))
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS kg_entities(
          entity TEXT PRIMARY KEY, kind TEXT, chunk_count INT DEFAULT 0);
        CREATE TABLE IF NOT EXISTS kg_edges(
          src TEXT, dst TEXT, rel TEXT, weight REAL DEFAULT 1.0,
          PRIMARY KEY(src,dst,rel));
        """)

    def _entities_in(self, text: str) -> set[str]:
        ents = {m.group(0) for m in _CAP.finditer(text)} - STOP
        ents |= {m.group(0).lower() for m in _KEYWORDS.finditer(text)}
        return {e for e in ents if len(e) > 2}

    def build(self, chunks: list[dict]):
        """chunks: [{chunk_id, doc_id, text}]"""
        ent_chunks: dict[str, set] = defaultdict(set)
        edge_w: Counter = Counter()
        for c in chunks:
            ents = self._entities_in(c["text"])
            for e in ents:
                ent_chunks[e].add(c["chunk_id"])
            for m in _REL.finditer(c["text"]):
                edge_w[(m.group(1).lower(), m.group(3).lower(),
                        m.group(2).lower())] += 1.0
        # co-occurrence edges (same chunk)
        for c in chunks:
            ents = sorted(self._entities_in(c["text"]))
            for i, a in enumerate(ents):
                for b in ents[i + 1:]:
                    edge_w[(a.lower(), b.lower(), "co-occurs")] += 0.2
        self.conn.execute("DELETE FROM kg_entities")
        self.conn.execute("DELETE FROM kg_edges")
        for e, cids in ent_chunks.items():
            kind = "term" if " " in e or "-" in e else "keyword"
            self.conn.execute(
                "INSERT OR REPLACE INTO kg_entities VALUES(?,?,?)",
                (e, kind, len(cids)))
        for (s, d, r), w in edge_w.items():
            if s != d:
                self.conn.execute(
                    "INSERT OR REPLACE INTO kg_edges VALUES(?,?,?,?)",
                    (s, d, r, w))
        self.conn.commit()

    def expand(self, query: str, hops: int = 1) -> set[str]:
        """Query entities → neighbor entities via edges."""
        q_ents = {e.lower() for e in self._entities_in(query)}
        seen = set(q_ents)
        frontier = set(q_ents)
        for _ in range(hops):
            nxt = set()
            for e in frontier:
                rows = self.conn.execute(
                    "SELECT dst FROM kg_edges WHERE src=? "
                    "UNION SELECT src FROM kg_edges WHERE dst=?", (e, e))
                for r in rows:
                    if r[0] not in seen:
                        nxt.add(r[0])
                        seen.add(r[0])
            frontier = nxt
        return seen

    def stats(self) -> dict:
        e = self.conn.execute("SELECT COUNT(*) c FROM kg_entities").fetchone()[0]
        d = self.conn.execute("SELECT COUNT(*) c FROM kg_edges").fetchone()[0]
        return {"entities": e, "edges": d}

    def close(self):
        self.conn.close()

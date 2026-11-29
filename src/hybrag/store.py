"""Storage: sqlite with FTS5 (BM25 arm) + JSON vectors (vector arm)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .chunker import Chunk
from .embed import HashEmbedder

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(
  doc_id TEXT PRIMARY KEY, title TEXT, path TEXT, indexed_at TEXT DEFAULT (datetime('now')));
CREATE TABLE IF NOT EXISTS chunks(
  chunk_id TEXT PRIMARY KEY, doc_id TEXT, doc_title TEXT, ordinal INT,
  heading TEXT, text TEXT, vector TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  chunk_id UNINDEXED, doc_id UNINDEXED, doc_title UNINDEXED,
  heading, text, tokenize='porter');
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    # -- writes ---------------------------------------------------------
    def upsert_doc(self, doc_id: str, title: str, path: str):
        self.conn.execute(
            "INSERT OR REPLACE INTO docs(doc_id,title,path) VALUES(?,?,?)",
            (doc_id, title, path))

    def delete_doc_chunks(self, doc_id: str):
        ids = [r["chunk_id"] for r in self.conn.execute(
            "SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,))]
        for cid in ids:
            self.conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (cid,))
            self.conn.execute("DELETE FROM chunks WHERE chunk_id=?", (cid,))

    def add_chunk(self, chunk: Chunk, vector: list[float]):
        self.conn.execute(
            "INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?,?,?)",
            (chunk.chunk_id, chunk.doc_id, chunk.doc_title, chunk.ordinal,
             chunk.heading, chunk.text, json.dumps(vector)))
        self.conn.execute(
            "INSERT INTO chunks_fts(chunk_id,doc_id,doc_title,heading,text)"
            " VALUES(?,?,?,?,?)",
            (chunk.chunk_id, chunk.doc_id, chunk.doc_title,
             chunk.heading, chunk.text))

    def commit(self):
        self.conn.commit()

    # -- reads ----------------------------------------------------------
    def all_vectors(self):
        for r in self.conn.execute("SELECT chunk_id, vector FROM chunks"):
            yield r["chunk_id"], json.loads(r["vector"])

    def chunk_texts(self, chunk_ids: list[str]) -> dict[str, dict]:
        if not chunk_ids:
            return {}
        q = ",".join("?" * len(chunk_ids))
        rows = self.conn.execute(
            f"SELECT * FROM chunks WHERE chunk_id IN ({q})", chunk_ids)
        return {r["chunk_id"]: dict(r) for r in rows}

    def fts_search(self, query: str, limit: int = 20) -> list[tuple[str, float]]:
        """BM25-ish ranking via FTS5 bm25(); lower score = better."""
        try:
            rows = self.conn.execute(
                "SELECT chunk_id, bm25(chunks_fts) AS score FROM chunks_fts"
                " WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
                (query, limit)).fetchall()
            return [(r["chunk_id"], -r["score"]) for r in rows]
        except sqlite3.OperationalError:
            return []

    def stats(self) -> dict:
        docs = self.conn.execute("SELECT COUNT(*) c FROM docs").fetchone()["c"]
        chunks = self.conn.execute("SELECT COUNT(*) c FROM chunks").fetchone()["c"]
        return {"docs": docs, "chunks": chunks}

    def close(self):
        self.conn.close()

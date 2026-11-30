"""Extractive answer synthesis over retrieval results.

Deterministic stand-in for an LLM reader: picks the highest-fused chunk,
trims it into an answer span, and attaches citations in
`doc_title › heading` form. Swap `synthesize()` for an LLM call that
receives the same (query, results) inputs.
"""
from __future__ import annotations

ANSWER_CHARS = 600


def synthesize(query: str, results: list[dict],
               answer_chars: int = ANSWER_CHARS) -> dict:
    """results: items from HybridSearch.search()['results']."""
    if not results:
        return {"query": query, "answer": None,
                "citations": [], "note": "no relevant chunks retrieved"}
    top = results[0]
    text = top["text"]
    answer = text if len(text) <= answer_chars else text[:answer_chars].rsplit(" ", 1)[0] + "…"
    citations = [
        {"doc": r["doc_title"], "heading": r["heading"] or "(intro)",
         "chunk_id": r["chunk_id"], "score": r["score"]}
        for r in results]
    return {"query": query, "answer": answer, "citations": citations}

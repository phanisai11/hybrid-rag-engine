"""Golden-set evaluation: recall@k and hit-rate over labeled queries.

Golden file format (JSON list):
  [{"query": "...", "expect_docs": ["doc-id", ...]}, ...]

doc_id matches Chunk.doc_id / the filename stem used at index time.
"""
from __future__ import annotations

import json
from pathlib import Path

from .search import HybridSearch


def load_golden(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())


def evaluate(hs: HybridSearch, cases: list[dict],
             top_k: int = 5) -> dict:
    per_case = []
    hits = 0
    recalls = []
    for case in cases:
        res = hs.search(case["query"], top_k)
        retrieved = {r["doc_id"] for r in res["results"]}
        expected = set(case["expect_docs"])
        inter = retrieved & expected
        recall = len(inter) / len(expected) if expected else 0.0
        hit = bool(inter)
        hits += int(hit)
        recalls.append(recall)
        per_case.append({
            "query": case["query"],
            "expected": sorted(expected),
            "retrieved": sorted(retrieved),
            "recall": round(recall, 3), "hit": hit})
    n = len(cases) or 1
    return {
        "cases": len(cases),
        "top_k": top_k,
        "hit_rate": round(hits / n, 3),
        "mean_recall": round(sum(recalls) / n, 3),
        "per_case": per_case,
    }

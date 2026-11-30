"""CLI: index a folder / query the index."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .answer import synthesize
from .eval import evaluate, load_golden
from .search import HybridSearch

DEFAULT_DB = "rag.db"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="hybrag",
                                description="Hybrid RAG: vector+BM25+semantic+GraphRAG")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("index", help="index a file or folder")
    i.add_argument("path", type=Path)
    i.add_argument("--db", default=DEFAULT_DB)

    q = sub.add_parser("query", help="search")
    q.add_argument("question")
    q.add_argument("--db", default=DEFAULT_DB)
    q.add_argument("--top-k", type=int, default=5)
    q.add_argument("--json", action="store_true")

    a = sub.add_parser("answer", help="retrieve + synthesize a cited answer")
    a.add_argument("question")
    a.add_argument("--db", default=DEFAULT_DB)
    a.add_argument("--top-k", type=int, default=5)

    e = sub.add_parser("eval", help="score retrieval against a golden set")
    e.add_argument("golden", type=Path, help="JSON: [{query, expect_docs}]")
    e.add_argument("--db", default=DEFAULT_DB)
    e.add_argument("--top-k", type=int, default=5)
    e.add_argument("--json", action="store_true")

    x = sub.add_parser("explain", help="show per-arm contribution for a query")
    x.add_argument("question")
    x.add_argument("--db", default=DEFAULT_DB)
    x.add_argument("--top-k", type=int, default=3)

    s = sub.add_parser("stats", help="index stats")
    s.add_argument("--db", default=DEFAULT_DB)

    args = p.parse_args(argv)
    hs = HybridSearch(args.db)

    if args.cmd == "index":
        files = ([args.path] if args.path.is_file()
                 else sorted(args.path.glob("*.md")) + sorted(args.path.glob("*.txt")))
        total = 0
        for f in files:
            n = hs.index_file(f)
            total += n
            print(f"indexed {f.name}: {n} chunks")
        print(f"total: {total} chunks | stats: {hs.stats()}")
    elif args.cmd == "query":
        res = hs.search(args.question, args.top_k)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Q: {res['query']}")
            for arm, hits in res["arms"].items():
                print(f"  {arm:9s}: {', '.join(hits[:3])}")
            print()
            for i, r in enumerate(res["results"], 1):
                print(f"[{i}] {r['doc_title']} › {r['heading'] or '(intro)'} "
                      f"(score {r['score']})")
                print(f"    {r['text'][:200]}...")
    elif args.cmd == "answer":
        res = hs.search(args.question, args.top_k)
        ans = synthesize(args.question, res["results"])
        if ans["answer"] is None:
            print("No relevant chunks found for that question.")
        else:
            print(f"Q: {ans['query']}\n")
            print(ans["answer"])
            print("\nSources:")
            for c in ans["citations"]:
                print(f"  - {c['doc']} › {c['heading']} "
                      f"({c['chunk_id']}, score {c['score']})")
    elif args.cmd == "eval":
        metrics = evaluate(hs, load_golden(args.golden), args.top_k)
        if args.json:
            print(json.dumps(metrics, indent=2))
        else:
            print(f"cases={metrics['cases']} top_k={metrics['top_k']} "
                  f"hit_rate={metrics['hit_rate']} "
                  f"mean_recall={metrics['mean_recall']}")
            for c in metrics["per_case"]:
                mark = "HIT " if c["hit"] else "MISS"
                print(f"  [{mark}] recall={c['recall']:.2f} "
                      f"Q: {c['query'][:60]}")
                if not c["hit"]:
                    print(f"        expected={c['expected']} "
                          f"got={c['retrieved'][:4]}")
    elif args.cmd == "explain":
        g = hs.graph.explain(args.question)
        res = hs.search(args.question, args.top_k, explain=True)
        print(f"Q: {args.question}\n")
        print("Graph entities:", ", ".join(g["query_entities"]) or "(none)")
        print(f"Graph neighbors: {len(g['neighbors'])} | "
              f"community members: {g['community_members_total']} "
              f"across communities")
        for e in g["edges"][:8]:
            print(f"  edge: {e['src']} -[{e['rel']}]-> {e['dst']} "
                  f"(w={e['weight']})")
        print()
        for i, r in enumerate(res["results"], 1):
            ranks = r.get("arm_ranks", {})
            arms = " ".join(f"{a}={ranks[a] or '-'}" for a in
                            ("vector", "bm25", "semantic", "graph"))
            print(f"[{i}] {r['doc_title']} › {r['heading'] or '(intro)'} "
                  f"score={r['score']}  arms: {arms}")
    else:
        print(json.dumps(hs.stats(), indent=2))
    hs.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

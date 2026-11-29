"""CLI: index a folder / query the index."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
    else:
        print(json.dumps(hs.stats(), indent=2))
    hs.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

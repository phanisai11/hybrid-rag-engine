"""Corpus-learned term expansion for the semantic arm.

Learns term→term associations from chunk co-occurrence (conditional
probability P(b|a) = cooc(a,b)/df(a)), persisted in the `expansions`
table. Complements the static SYNONYMS map: synonyms cover vocabulary
the corpus never uses; learned expansion covers corpus-specific jargon
("settlement", "ledger-worker", "poison message").
"""
from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(text.lower()))

MIN_COND_PROB = 0.25
TOP_PER_TERM = 4

_STOPWORDS = frozenset("""
a an and are as at be but by for from has have he her his i in is it its
of on or our she so that the their them they this to was we were will with
you your not no do does did can could should would may might must shall
over under between into about after before during each other such only own
same than too very just also""".split())


class TermExpander:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS expansions(
          term TEXT PRIMARY KEY, related TEXT, score REAL);
        """)

    def build(self, chunks: list[dict]) -> int:
        """chunks: [{chunk_id, text}]. Rebuilds the whole table."""
        df: Counter = Counter()
        cooc: Counter = Counter()
        tokenized = []
        for c in chunks:
            toks = _tokens(c["text"])
            tokenized.append(toks)
            for t in toks:
                df[t] += 1
        for toks in tokenized:
            uniq = sorted(toks)
            for a in uniq:
                for b in uniq:
                    if a != b:
                        cooc[(a, b)] += 1

        best: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for (a, b), n in cooc.items():
            if df[a] == 0 or a in _STOPWORDS or b in _STOPWORDS:
                continue
            p = n / df[a]
            if p >= MIN_COND_PROB:
                best[a].append((b, p))

        self.conn.execute("DELETE FROM expansions")
        count = 0
        for term, rels in best.items():
            rels.sort(key=lambda x: -x[1])
            top = rels[:TOP_PER_TERM]
            self.conn.execute(
                "INSERT OR REPLACE INTO expansions VALUES(?,?,?)",
                (term, json.dumps([t for t, _ in top]),
                 round(top[0][1], 3) if top else 0.0))
            count += 1
        self.conn.commit()
        return count

    def learned(self, term: str) -> list[str]:
        row = self.conn.execute(
            "SELECT related FROM expansions WHERE term=?", (term,)).fetchone()
        return json.loads(row[0]) if row else []

    def expand(self, query: str, per_term: int = 3) -> set[str]:
        """Query tokens + learned associates (top per_term each)."""
        out = set(_tokens(query))
        for t in list(out):
            out.update(self.learned(t)[:per_term])
        return out

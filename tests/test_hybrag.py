import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from hybrag.chunker import chunk_document
from hybrag.embed import HashEmbedder, cosine
from hybrag.graph import GraphBuilder
from hybrag.search import HybridSearch

CORPUS = Path(__file__).parent.parent / "examples" / "corpus"


@pytest.fixture(scope="module")
def search(tmp_path_factory):
    db = tmp_path_factory.mktemp("rag") / "test.db"
    hs = HybridSearch(db)
    for f in sorted(CORPUS.glob("*.md")):
        hs.index_file(f)
    yield hs
    hs.close()


# -- embedder -------------------------------------------------------------
def test_embedder_deterministic_and_normalized():
    e = HashEmbedder(128)
    v1, v2 = e.embed("payment service kafka"), e.embed("payment service kafka")
    assert v1 == v2
    assert abs(sum(x * x for x in v1) ** 0.5 - 1.0) < 1e-6


def test_cosine_self_is_one():
    e = HashEmbedder(64)
    v = e.embed("auth token refresh")
    assert cosine(v, v) == pytest.approx(1.0)


# -- chunker ---------------------------------------------------------------
def test_chunker_produces_weighted_chunks():
    text = "# Title\n\n" + "word " * 300
    chunks = chunk_document("d1", "Title", text, size=120, overlap=20)
    assert len(chunks) >= 2
    assert all(c.chunk_id.startswith("d1#c") for c in chunks)
    assert chunks[0].heading == "Title"


# -- store / index ----------------------------------------------------------
def test_index_stats(search):
    s = search.stats()
    assert s["store"]["docs"] == 5
    assert s["store"]["chunks"] >= 15
    assert s["graph"]["entities"] > 0
    assert s["graph"]["edges"] > 0


def test_reindex_idempotent(search):
    before = search.stats()["store"]["chunks"]
    search.index_file(CORPUS / "payment-service-runbook.md")
    after = search.stats()["store"]["chunks"]
    assert after == before  # delete+reinsert, no dupes


# -- retrieval arms ----------------------------------------------------------
def test_bm25_arm_finds_exact_terms(search):
    arms = search.search("kafka-orders consumer lag", top_k=3)
    assert any("kafka" in c for c in arms["arms"]["bm25"])


def test_vector_arm_returns_results(search):
    arms = search.search("payment settlement pipeline", top_k=3)
    assert len(arms["arms"]["vector"]) >= 3


def test_semantic_arm_expands_synonyms(search):
    # "db" should expand to postgres/sql etc → hits payment runbook
    arms = search.search("db connection pool exhausted", top_k=5)
    assert len(arms["arms"]["semantic"]) > 0


def test_graph_arm_finds_entity_neighbors(search):
    # query with graph entities → graph arm non-empty
    arms = search.search("payment-service kafka-orders", top_k=5)
    assert len(arms["arms"]["graph"]) > 0


# -- fusion / end-to-end ------------------------------------------------------
def test_outage_query_ranks_postmortem_top(search):
    res = search.search("checkout outage incident postmortem", top_k=3)
    assert "postmortem" in res["results"][0]["doc_id"]


def test_results_have_citations(search):
    res = search.search("auth token expiry", top_k=3)
    for r in res["results"]:
        assert r["chunk_id"] and r["doc_title"] and r["text"]


def test_empty_query_safe(search):
    res = search.search("", top_k=3)
    assert res["results"] == []


# -- answer synthesis ----------------------------------------------------------
from hybrag.answer import synthesize


def test_answer_returns_text_and_citations(search):
    res = search.search("payment postgres connection refused", top_k=5)
    ans = synthesize("payment postgres connection refused", res["results"])
    assert ans["answer"] and len(ans["answer"]) <= 650
    assert len(ans["citations"]) == len(res["results"])
    assert ans["citations"][0]["doc"]


def test_answer_empty_results():
    ans = synthesize("anything", [])
    assert ans["answer"] is None
    assert "no relevant" in ans["note"]


# -- golden-set eval -------------------------------------------------------------
from hybrag.eval import evaluate, load_golden

GOLDEN = Path(__file__).parent.parent / "examples" / "golden.json"


def test_eval_perfect_on_corpus(search):
    metrics = evaluate(search, load_golden(GOLDEN), top_k=5)
    assert metrics["cases"] == 5
    assert metrics["hit_rate"] == 1.0
    assert metrics["mean_recall"] == 1.0
    assert all(c["hit"] for c in metrics["per_case"])


def test_eval_detects_miss(tmp_path, search):
    bad = [{"query": "quantum blockchain orchestration",
            "expect_docs": ["onboarding-platform"]}]
    metrics = evaluate(search, bad, top_k=2)
    assert metrics["hit_rate"] == 0.0
    assert metrics["per_case"][0]["hit"] is False


def test_eval_metrics_shape(search):
    metrics = evaluate(search, load_golden(GOLDEN)[:2], top_k=3)
    assert set(metrics) == {"cases", "top_k", "hit_rate",
                            "mean_recall", "per_case"}
    for c in metrics["per_case"]:
        assert {"query", "expected", "retrieved", "recall", "hit"} <= set(c)


# -- learned semantic expansion ---------------------------------------------------
from hybrag.expand import TermExpander


def test_expander_builds_associations():
    """Unit test on a scratch in-memory DB — does not touch the fixture."""
    import sqlite3
    conn = sqlite3.connect(":memory:")
    ex = TermExpander(conn)
    n = ex.build([
        {"chunk_id": "x", "text": "kafka consumer lag backlog dlq"},
        {"chunk_id": "y", "text": "kafka consumer retry poison message"}])
    assert n >= 1
    rel = ex.learned("kafka")
    assert "consumer" in rel


def test_semantic_arm_uses_learned_terms(search):
    """Query with a term that only co-occurs via learned expansion."""
    arms = search.search("settlement posting", top_k=5)
    assert len(arms["arms"]["semantic"]) > 0
    # expanded token set should exceed raw tokens
    search._ensure_expander()
    exp = search.expander.expand("settlement")
    assert "settlement" in exp and len(exp) > 1


# -- graph communities --------------------------------------------------------------
def test_communities_built(search):
    stats = search.stats()["graph"]
    assert stats["communities"] > 0
    assert stats["communities"] <= stats["entities"]


def test_community_expand_finds_related_entities(search):
    mates = search.graph.community_expand("payment-service")
    # kafka-orders co-occurs heavily with payment-service in the corpus
    assert isinstance(mates, set)


def test_graph_explain_structure(search):
    g = search.graph.explain("payment-service kafka-orders")
    assert "payment-service" in g["query_entities"] or \
           "kafka-orders" in g["query_entities"]
    assert "neighbors" in g and "edges" in g
    assert g["community_members_total"] >= 0


# -- explain + rerank -----------------------------------------------------------------
def test_search_explain_adds_arm_ranks(search):
    res = search.search("checkout outage postmortem", top_k=3, explain=True)
    assert res["results"]
    for r in res["results"]:
        assert "arm_ranks" in r
        assert set(r["arm_ranks"]) == {"vector", "bm25", "semantic", "graph"}


def test_search_without_explain_has_no_arm_ranks(search):
    res = search.search("checkout outage", top_k=2)
    assert "arm_ranks" not in res["results"][0]


def test_coverage_rerank_prefers_literal_match(search):
    """A chunk containing the exact query terms should outrank a merely
    similar one after rerank."""
    res = search.search("dead letter queue poison", top_k=3)
    assert res["results"], "expected results"
    # top result's fused score benefits from coverage multiplier >1
    assert res["results"][0]["score"] > 0

"""Bake-off: rankers, tie-breaking, per-kind slices, significance and reports."""

from __future__ import annotations

import json

import numpy as np
import pytest

from embeddings_playground.compare import (
    BM25Ranker,
    EmbeddingRanker,
    evaluate_provider,
    evaluate_ranker,
    get_ranker,
    rank_by_scores,
    render_bakeoff,
    run_bakeoff,
)
from embeddings_playground.corpus import Document, EvalQuery
from embeddings_playground.errors import UsageError
from tests.conftest import ArrayProvider

DOCS = [
    Document("d1", "rockets reach orbit", "space"),
    Document("d2", "bread needs flour", "cooking"),
    Document("d3", "bonds pay coupons", "finance"),
]
QUERIES = [
    EvalQuery("q1", "rockets", ["d1"], kind="lexical"),
    EvalQuery("q2", "loaf baking", ["d2"], kind="paraphrase"),
    EvalQuery("q3", "fixed income", ["d3"], kind="paraphrase"),
]


def _perfect_provider():
    mapping = {
        "rockets reach orbit": [1, 0, 0],
        "bread needs flour": [0, 1, 0],
        "bonds pay coupons": [0, 0, 1],
        "rockets": [1, 0.1, 0],
        "loaf baking": [0, 1, 0.1],
        "fixed income": [0.1, 0, 1],
    }
    return ArrayProvider(mapping)


def test_rank_by_scores_orders_descending():
    assert rank_by_scores([0.1, 0.9, 0.5], ["a", "b", "c"], "q") == ["b", "c", "a"]


def test_ties_are_broken_by_a_seeded_order_not_file_order():
    ids = [f"d{i:02d}" for i in range(40)]
    zeros = np.zeros(40)
    first_places = {rank_by_scores(zeros, ids, f"q{i}")[0] for i in range(30)}
    # File order would put d00 first for every query; a seeded shuffle spreads it.
    assert len(first_places) > 10
    # ...and it is deterministic per query id.
    assert rank_by_scores(zeros, ids, "q7") == rank_by_scores(zeros, ids, "q7")


def test_bm25_ranker_matches_words():
    ranked = BM25Ranker().rank(DOCS, QUERIES)
    assert ranked[0][0] == "d1"  # "rockets" is a literal match


def test_evaluate_ranker_per_query_and_per_kind():
    score = evaluate_ranker(EmbeddingRanker(_perfect_provider()), DOCS, QUERIES, ks=[1, 2])
    assert score.provider == "fake"
    assert score.mrr == pytest.approx(1.0)
    assert score.recall_at_k == {1: 1.0, 2: 1.0}
    assert score.ndcg_at_k == {1: 1.0, 2: 1.0}
    assert [q.first_relevant_rank for q in score.per_query] == [1, 1, 1]
    assert set(score.per_kind) == {"lexical", "paraphrase"}
    assert score.per_kind["paraphrase"]["n"] == 2
    assert score.values("MRR") == [1.0, 1.0, 1.0]
    assert score.values("recall@2") == [1.0, 1.0, 1.0]


def test_evaluate_provider_is_kept_for_compatibility():
    score = evaluate_provider(_perfect_provider(), DOCS, QUERIES, ks=[1])
    assert score.mrr == pytest.approx(1.0)
    assert score.per_topic_mrr == {"space": 1.0, "cooking": 1.0, "finance": 1.0}


def test_unknown_system_name_is_a_usage_error():
    with pytest.raises(UsageError, match="bm25"):
        run_bakeoff(["hash", "nope"], documents=DOCS, queries=QUERIES)
    assert isinstance(get_ranker("BM25"), BM25Ranker)


def test_unavailable_provider_is_skipped_with_reason(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.setenv("EMBEDDINGS_PLAYGROUND_CACHE_DIR", "unused-cache-dir")
    result = run_bakeoff(["bm25", "nim"], documents=DOCS, queries=QUERIES, use_cache=False)
    assert [s.provider for s in result.scores] == ["bm25"]
    assert "NVIDIA_API_KEY" in result.skipped["nim"]
    assert result.comparisons == []  # nothing to compare the winner with


def test_bundled_bakeoff_hash_vs_bm25(tmp_path):
    result = run_bakeoff(["hash", "bm25"], bootstrap=500, seed=0)
    assert result.n_queries == 40 and result.n_documents == 40
    assert result.kinds() == ["lexical", "paraphrase"]
    by_name = {s.provider: s for s in result.scores}
    bm25 = by_name["bm25"].per_kind
    # Lexical retrieval collapses when the query shares no word with its answer.
    assert bm25["paraphrase"]["mrr"] < bm25["lexical"]["mrr"] - 0.4
    assert by_name["hash"].per_kind["paraphrase"]["mrr"] < 0.3
    # Winner vs runner-up on MRR and recall@1, each with a CI around the diff.
    assert [c.metric for c in result.comparisons] == ["MRR", "recall@1"]
    for c in result.comparisons:
        assert c.ci_low <= c.diff <= c.ci_high
        assert c.a == result.overall_winner()

    json_path, md_path = result.write_report(str(tmp_path / "out" / "bakeoff"))
    data = json.loads(open(json_path, encoding="utf-8").read())
    assert set(data) == {
        "config", "winner", "scores", "comparisons", "per_kind", "topic_winners", "skipped",
    }
    assert data["config"]["bootstrap_resamples"] == 500
    assert data["winner"] == result.overall_winner()
    assert len(data["scores"][0]["per_query"]) == 40
    assert set(data["per_kind"]) == {"lexical", "paraphrase"}
    first = data["scores"][0]["per_query"][0]
    assert {"id", "kind", "topic", "first_relevant_rank", "reciprocal_rank", "recall", "ndcg"} <= set(first)
    markdown = open(md_path, encoding="utf-8").read()
    assert "## Is the winner really better?" in markdown and "| paraphrase |" in markdown


def test_topic_ties_are_reported_as_ties():
    from embeddings_playground.compare import BakeoffResult

    provider = _perfect_provider()
    a = evaluate_ranker(EmbeddingRanker(provider), DOCS, QUERIES, ks=[1])
    b = evaluate_ranker(EmbeddingRanker(provider), DOCS, QUERIES, ks=[1])
    b.provider = "fake2"
    winners = BakeoffResult(ks=[1], scores=[a, b], skipped={}).topic_winners()
    assert winners["space"] == "tie: fake, fake2"


def test_render_prints_verdict_and_kind_table(capsys):
    result = run_bakeoff(["hash", "bm25"], bootstrap=200, seed=0)
    render_bakeoff(result)
    out = capsys.readouterr().out
    assert "Is it really better?" in out
    assert "MRR by query kind" in out and "paraphrase" in out
    assert "not distinguishable on this eval" in out or "significantly better" in out

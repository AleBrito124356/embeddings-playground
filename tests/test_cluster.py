"""Tests for clustering shapes and auto-k selection."""

from __future__ import annotations

import numpy as np

from embeddings_playground.cluster import (
    choose_k,
    cluster_corpus,
    kmeans_cluster,
    representative_members,
)
from embeddings_playground.corpus import Document
from tests.conftest import ArrayProvider


def test_choose_k_finds_three_blobs(blobs):
    embeddings, _ = blobs
    best_k, scores = choose_k(embeddings, k_min=2, k_max=6)
    assert best_k == 3
    assert set(scores).issubset(set(range(2, 7)))
    assert all(-1.0 <= v <= 1.0 for v in scores.values())


def test_kmeans_cluster_shapes(blobs):
    embeddings, _ = blobs
    labels, centroids = kmeans_cluster(embeddings, k=3)
    assert labels.shape == (len(embeddings),)
    assert centroids.shape[0] == 3
    assert centroids.shape[1] == embeddings.shape[1]
    assert set(labels.tolist()) == {0, 1, 2}


def test_kmeans_recovers_blob_structure(blobs):
    embeddings, true_labels = blobs
    labels, _ = kmeans_cluster(embeddings, k=3)
    # Each true blob should map to a single predicted cluster (allowing relabel).
    for cid in set(true_labels.tolist()):
        preds = labels[true_labels == cid]
        assert len(set(preds.tolist())) == 1


def test_representative_members_counts(blobs):
    embeddings, _ = blobs
    labels, centroids = kmeans_cluster(embeddings, k=3)
    texts = [f"doc-{i}" for i in range(len(embeddings))]
    reps = representative_members(embeddings, labels, centroids, texts, top_n=4)
    assert set(reps) == {0, 1, 2}
    for members in reps.values():
        assert 1 <= len(members) <= 4
        assert all(m in texts for m in members)


def test_cluster_corpus_without_nim_uses_majority_label():
    # Two clean topics, 3 docs each; embeddings encode the split directly.
    docs = [
        Document(id="a1", text="a1", label="alpha"),
        Document(id="a2", text="a2", label="alpha"),
        Document(id="a3", text="a3", label="alpha"),
        Document(id="b1", text="b1", label="beta"),
        Document(id="b2", text="b2", label="beta"),
        Document(id="b3", text="b3", label="beta"),
    ]
    mapping = {
        "a1": [1.0, 0.0], "a2": [0.98, 0.02], "a3": [0.96, 0.05],
        "b1": [0.0, 1.0], "b2": [0.02, 0.98], "b3": [0.05, 0.96],
    }
    provider = ArrayProvider(mapping)
    result = cluster_corpus(provider, docs, k=2, use_nim=False)
    assert result.k == 2
    assert len(result.clusters) == 2
    labels = {c.label for c in result.clusters}
    assert labels == {"alpha", "beta"}
    total = sum(c.size for c in result.clusters)
    assert total == len(docs)


# --- labelers, validation, agreement ------------------------------------------

import csv  # noqa: E402

import pytest  # noqa: E402

from embeddings_playground.cluster import (  # noqa: E402
    _clean_llm_label,
    agreement_scores,
    ctfidf_keywords,
    label_cluster_with_nim,
    purity_score,
    write_assignments,
)
from embeddings_playground.errors import ProviderUnavailable, UsageError  # noqa: E402
from embeddings_playground.llm import LabelCache  # noqa: E402

TOPIC_DOCS = [
    Document("s1", "The rocket reached orbit around the planet", "space"),
    Document("s2", "A planet orbit is shaped by gravity", "space"),
    Document("s3", "Telescopes watch the planet and its orbit", "space"),
    Document("c1", "Knead the dough and bake the bread", "cooking"),
    Document("c2", "Fresh bread needs flour and a hot oven", "cooking"),
    Document("c3", "Bake the dough until the bread is golden", "cooking"),
]
TOPIC_VECTORS = {
    d.text: ([1.0, 0.05 * i, 0.0] if d.label == "space" else [0.0, 0.05 * i, 1.0])
    for i, d in enumerate(TOPIC_DOCS)
}


class _FakeChat:
    """Minimal stand-in for an OpenAI client's chat.completions.create."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.calls += 1
                reply = outer.replies.pop(0) if outer.replies else "Fallback Name"
                if isinstance(reply, BaseException):
                    raise reply

                class _Msg:
                    content = reply

                class _Choice:
                    message = _Msg()

                class _Resp:
                    choices = [_Choice()]

                return _Resp()

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def test_ctfidf_returns_each_clusters_distinctive_words():
    keywords = ctfidf_keywords(
        {0: [d.text for d in TOPIC_DOCS[:3]], 1: [d.text for d in TOPIC_DOCS[3:]]}, top_n=2
    )
    assert keywords[0] == ["orbit", "planet"]
    assert keywords[1] == ["bread", "bake"] or keywords[1] == ["bread", "dough"]
    assert not set(keywords[0]) & set(keywords[1])


def test_ctfidf_ignores_stopwords_and_handles_empty_clusters():
    keywords = ctfidf_keywords({0: ["the and of"], 1: ["solar wind"]})
    assert keywords[0] == []
    assert keywords[1][0] in {"solar", "wind"}


def test_keywords_labeler_names_clusters_and_scores_agreement():
    result = cluster_corpus(ArrayProvider(TOPIC_VECTORS), TOPIC_DOCS, k=2, labeler="keywords")
    names = {c.label for c in result.clusters}
    assert any("orbit" in n or "planet" in n for n in names)
    assert any("bread" in n for n in names)
    assert result.labeler == "keywords"
    assert result.silhouette is not None  # reported for a fixed k too
    assert result.agreement == pytest.approx({"purity": 1.0, "ari": 1.0, "nmi": 1.0})
    shares = {c.majority_label: c.majority_share for c in result.clusters}
    assert shares == {"space": 1.0, "cooking": 1.0}


def test_auto_labeler_without_key_says_it_used_keywords(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    result = cluster_corpus(ArrayProvider(TOPIC_VECTORS), TOPIC_DOCS, k=2)
    assert result.labeler == "keywords"
    assert any("NVIDIA_API_KEY is not set" in note for note in result.notes)


def test_nim_labeler_uses_the_model_and_caches_names(tmp_path):
    cache = LabelCache(str(tmp_path / "labels.json"))
    client = _FakeChat(['"Space Science."\nextra line', "Baking Bread"])
    result = cluster_corpus(
        ArrayProvider(TOPIC_VECTORS), TOPIC_DOCS, k=2, labeler="nim",
        nim_client=client, label_cache=cache,
    )
    assert {c.label for c in result.clusters} == {"Space Science", "Baking Bread"}
    assert client.calls == 2 and result.labeler == "nim"
    # Second run: every name comes from the cache, no chat call at all.
    again = cluster_corpus(
        ArrayProvider(TOPIC_VECTORS), TOPIC_DOCS, k=2, labeler="nim",
        nim_client=client, label_cache=LabelCache(str(tmp_path / "labels.json")),
    )
    assert client.calls == 2
    assert {c.label for c in again.clusters} == {"Space Science", "Baking Bread"}


def test_nim_failure_falls_back_to_keywords_and_says_why(tmp_path):
    client = _FakeChat([ProviderUnavailable("NVIDIA NIM rate limit reached (HTTP 429).")])
    result = cluster_corpus(
        ArrayProvider(TOPIC_VECTORS), TOPIC_DOCS, k=2, labeler="nim",
        nim_client=client, label_cache=LabelCache(str(tmp_path / "l.json")),
    )
    assert result.labeler == "keywords"
    assert any("rate limit" in note and "fell back to keywords" in note for note in result.notes)


def test_empty_model_reply_becomes_unnamed_instead_of_index_error():
    assert _clean_llm_label("") == ""
    assert _clean_llm_label("\n\n  \n") == ""
    assert _clean_llm_label("  'Personal Finance'.  \nmore") == "Personal Finance"
    assert label_cluster_with_nim(["a", "b"], client=_FakeChat([""])) == "Unnamed Cluster"


def test_majority_labeler_needs_labels():
    unlabeled = [Document(d.id, d.text) for d in TOPIC_DOCS]
    with pytest.raises(UsageError, match="needs a label on every document"):
        cluster_corpus(ArrayProvider(TOPIC_VECTORS), unlabeled, k=2, labeler="majority")
    # --no-nim on unlabeled data quietly means keywords (there is no majority).
    result = cluster_corpus(ArrayProvider(TOPIC_VECTORS), unlabeled, k=2, use_nim=False)
    assert result.labeler == "keywords" and result.agreement is None


@pytest.mark.parametrize("k", [1, 6, 50])
def test_k_out_of_range_is_a_usage_error(k):
    with pytest.raises(UsageError, match="out of range"):
        cluster_corpus(ArrayProvider(TOPIC_VECTORS), TOPIC_DOCS, k=k, labeler="keywords")


def test_too_few_documents():
    with pytest.raises(UsageError, match="at least 3 documents"):
        cluster_corpus(ArrayProvider(TOPIC_VECTORS), TOPIC_DOCS[:2], labeler="keywords")


def test_purity_and_agreement_by_hand():
    truth = ["a", "a", "a", "b", "b", "b"]
    assert purity_score(truth, [0, 0, 1, 1, 1, 1]) == pytest.approx(5 / 6)
    scores = agreement_scores(truth, [0, 0, 0, 1, 1, 1])
    assert scores == pytest.approx({"purity": 1.0, "ari": 1.0, "nmi": 1.0})
    assert agreement_scores(truth, [0, 1, 0, 1, 0, 1])["ari"] < 0.1


def test_write_assignments(tmp_path):
    result = cluster_corpus(ArrayProvider(TOPIC_VECTORS), TOPIC_DOCS, k=2, labeler="keywords")
    path = write_assignments(result, TOPIC_DOCS, str(tmp_path / "out" / "a.csv"))
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert [r["id"] for r in rows] == [d.id for d in TOPIC_DOCS]
    assert rows[0]["cluster"] == rows[1]["cluster"] != rows[3]["cluster"]
    assert rows[0]["cluster_name"]

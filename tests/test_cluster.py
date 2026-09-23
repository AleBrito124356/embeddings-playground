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

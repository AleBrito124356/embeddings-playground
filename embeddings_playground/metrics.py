"""Vector math and retrieval metrics.

Pure NumPy with no provider or network dependency, so this is the layer the
test-suite pins down. Everything downstream (search, cluster, compare, dedup)
builds on these functions.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np


def l2_normalize(vectors: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """Scale vectors to unit L2 norm along ``axis`` (zero vectors stay zero)."""
    vectors = np.asarray(vectors, dtype=np.float64)
    norm = np.linalg.norm(vectors, axis=axis, keepdims=True)
    return vectors / np.maximum(norm, eps)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two 1-D vectors, in the range [-1, 1]."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def cosine_similarity_matrix(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Full cosine-similarity matrix between two stacks of row vectors.

    Returns an array of shape (len(rows), len(cols)).
    """
    r = l2_normalize(np.atleast_2d(np.asarray(rows, dtype=np.float64)))
    c = l2_normalize(np.atleast_2d(np.asarray(cols, dtype=np.float64)))
    return r @ c.T


def top_k(scores: Sequence[float], k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Indices and values of the ``k`` largest scores, sorted descending."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    n = scores.size
    if n == 0 or k <= 0:
        return np.array([], dtype=int), np.array([], dtype=np.float64)
    k = min(k, n)
    part = np.argpartition(-scores, k - 1)[:k]
    order = part[np.argsort(-scores[part], kind="stable")]
    return order, scores[order]


def rank_indices(scores: Sequence[float]) -> np.ndarray:
    """All indices sorted by score, highest first (a full ranking)."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    return np.argsort(-scores, kind="stable")


def recall_at_k(ranked_ids: Iterable[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of the relevant ids that appear in the top-k of ``ranked_ids``."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    retrieved = list(ranked_ids)[:k]
    hits = sum(1 for doc_id in retrieved if doc_id in relevant)
    return hits / len(relevant)


def precision_at_k(ranked_ids: Iterable[str], relevant_ids: Iterable[str], k: int) -> float:
    """Fraction of the top-k retrieved ids that are relevant."""
    if k <= 0:
        return 0.0
    relevant = set(relevant_ids)
    retrieved = list(ranked_ids)[:k]
    if not retrieved:
        return 0.0
    hits = sum(1 for doc_id in retrieved if doc_id in relevant)
    return hits / len(retrieved)


def reciprocal_rank(ranked_ids: Iterable[str], relevant_ids: Iterable[str]) -> float:
    """Reciprocal of the rank of the first relevant id (0.0 if none present)."""
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    ranked_lists: Sequence[Iterable[str]], relevant_lists: Sequence[Iterable[str]]
) -> float:
    """Mean reciprocal rank across several queries."""
    if not ranked_lists:
        return 0.0
    values = [
        reciprocal_rank(ranked, relevant)
        for ranked, relevant in zip(ranked_lists, relevant_lists)
    ]
    return float(np.mean(values))


def average_recall_at_k(
    ranked_lists: Sequence[Iterable[str]], relevant_lists: Sequence[Iterable[str]], k: int
) -> float:
    """Mean recall@k across several queries."""
    if not ranked_lists:
        return 0.0
    values = [
        recall_at_k(ranked, relevant, k)
        for ranked, relevant in zip(ranked_lists, relevant_lists)
    ]
    return float(np.mean(values))


def first_relevant_rank(ranked_ids: Iterable[str], relevant_ids: Iterable[str]) -> Optional[int]:
    """1-based rank of the first relevant id, or ``None`` if none is ranked."""
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return rank
    return None


def ndcg_at_k(ranked_ids: Iterable[str], relevant_ids: Iterable[str], k: int) -> float:
    """Normalised discounted cumulative gain at ``k`` with binary relevance.

    DCG@k = sum over the top-k positions i (1-based) of rel_i / log2(i + 1);
    it is divided by the DCG of an ideal ranking that puts every relevant id
    first. 1.0 means all relevant ids occupy the top positions.
    """
    relevant = set(relevant_ids)
    if not relevant or k <= 0:
        return 0.0
    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, doc_id in enumerate(list(ranked_ids)[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal


def mean_ndcg_at_k(
    ranked_lists: Sequence[Iterable[str]], relevant_lists: Sequence[Iterable[str]], k: int
) -> float:
    """Mean nDCG@k across several queries."""
    if not ranked_lists:
        return 0.0
    values = [
        ndcg_at_k(ranked, relevant, k) for ranked, relevant in zip(ranked_lists, relevant_lists)
    ]
    return float(np.mean(values))

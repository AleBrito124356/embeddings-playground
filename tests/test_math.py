"""Tests for the cosine / recall@k / MRR math."""

from __future__ import annotations

import math

import numpy as np
import pytest

from embeddings_playground.metrics import (
    average_recall_at_k,
    cosine_similarity,
    cosine_similarity_matrix,
    first_relevant_rank,
    l2_normalize,
    mean_ndcg_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    rank_indices,
    recall_at_k,
    reciprocal_rank,
    top_k,
)


def test_cosine_identical_orthogonal_opposite():
    assert cosine_similarity([1, 0, 0], [1, 0, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0, 0], [0, 1, 0]) == pytest.approx(0.0)
    assert cosine_similarity([1, 0, 0], [-1, 0, 0]) == pytest.approx(-1.0)


def test_cosine_scale_invariant():
    assert cosine_similarity([2, 0], [9, 0]) == pytest.approx(1.0)


def test_cosine_zero_vector_is_zero():
    assert cosine_similarity([0, 0, 0], [1, 2, 3]) == 0.0


def test_l2_normalize_unit_norm():
    normed = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.linalg.norm(normed[0]) == pytest.approx(1.0)
    # Zero vectors stay finite (not NaN) thanks to the epsilon floor.
    assert np.all(np.isfinite(normed[1]))


def test_cosine_matrix_shape_and_values():
    rows = np.array([[1.0, 0.0], [0.0, 1.0]])
    cols = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    sims = cosine_similarity_matrix(rows, cols)
    assert sims.shape == (2, 3)
    assert sims[0, 0] == pytest.approx(1.0)
    assert sims[0, 1] == pytest.approx(1 / math.sqrt(2))
    assert sims[1, 2] == pytest.approx(1.0)


def test_top_k_orders_descending_and_truncates():
    idx, scores = top_k([0.1, 0.9, 0.5, 0.7], k=2)
    assert list(idx) == [1, 3]
    assert list(scores) == pytest.approx([0.9, 0.7])


def test_top_k_handles_k_larger_than_n():
    idx, _ = top_k([0.2, 0.8], k=10)
    assert list(idx) == [1, 0]


def test_top_k_empty():
    idx, scores = top_k([], k=3)
    assert idx.size == 0 and scores.size == 0


def test_rank_indices_full_order():
    assert list(rank_indices([0.3, 0.1, 0.9])) == [2, 0, 1]


def test_recall_at_k():
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, ["b"], k=2) == pytest.approx(1.0)
    assert recall_at_k(ranked, ["c"], k=2) == pytest.approx(0.0)
    assert recall_at_k(ranked, ["b", "d"], k=4) == pytest.approx(1.0)
    assert recall_at_k(ranked, ["b", "d"], k=2) == pytest.approx(0.5)


def test_recall_empty_relevant():
    assert recall_at_k(["a"], [], k=1) == 0.0


def test_precision_at_k():
    ranked = ["a", "b", "c"]
    assert precision_at_k(ranked, ["a", "c"], k=2) == pytest.approx(0.5)
    assert precision_at_k(ranked, ["a"], k=0) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], ["b"]) == pytest.approx(0.5)
    assert reciprocal_rank(["a", "b", "c"], ["a"]) == pytest.approx(1.0)
    assert reciprocal_rank(["a", "b", "c"], ["z"]) == 0.0


def test_mean_reciprocal_rank_and_average_recall():
    ranked = [["a", "b"], ["b", "a"]]
    relevant = [["a"], ["a"]]
    # ranks: 1 and 2 -> (1 + 0.5) / 2
    assert mean_reciprocal_rank(ranked, relevant) == pytest.approx(0.75)
    assert average_recall_at_k(ranked, relevant, k=1) == pytest.approx(0.5)
    assert average_recall_at_k(ranked, relevant, k=2) == pytest.approx(1.0)


def test_ndcg_single_relevant_hand_computed():
    # relevant at rank 2: DCG = 1/log2(3); ideal DCG = 1/log2(2) = 1
    assert ndcg_at_k(["a", "b", "c"], ["b"], k=3) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(["a", "b", "c"], ["a"], k=1) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "b", "c"], ["c"], k=2) == 0.0


def test_ndcg_two_relevant_hand_computed():
    # relevant at ranks 1 and 3: DCG = 1 + 1/log2(4) = 1.5
    # ideal: ranks 1 and 2 -> 1 + 1/log2(3) = 1.6309...
    expected = 1.5 / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "b", "c", "d"], ["a", "c"], k=3) == pytest.approx(expected)
    assert expected == pytest.approx(0.91972, abs=1e-5)


def test_ndcg_ideal_is_capped_at_k():
    # 3 relevant docs but k=2: a perfect top-2 is still a perfect score.
    assert ndcg_at_k(["a", "b", "x"], ["a", "b", "c"], k=2) == pytest.approx(1.0)
    assert ndcg_at_k(["a"], [], k=3) == 0.0


def test_mean_ndcg_and_first_relevant_rank():
    ranked = [["a", "b"], ["b", "a"]]
    relevant = [["a"], ["a"]]
    assert mean_ndcg_at_k(ranked, relevant, k=2) == pytest.approx((1 + 1 / math.log2(3)) / 2)
    assert first_relevant_rank(["x", "y", "a"], ["a"]) == 3
    assert first_relevant_rank(["x"], ["a"]) is None

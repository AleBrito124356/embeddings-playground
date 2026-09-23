"""Tests for near-duplicate detection and thresholding."""

from __future__ import annotations

import numpy as np
import pytest

from embeddings_playground.dedup import (
    dedup_dataframe,
    find_near_duplicates,
    group_duplicates,
    pairwise_duplicate_pairs,
)
from tests.conftest import ArrayProvider


def _emb():
    # Rows 0 and 1 nearly identical; row 2 nearly identical to them but a bit
    # further; row 3 orthogonal (clearly unique).
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.999, 0.03, 0.0],
            [0.95, 0.30, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def test_pairwise_pairs_respect_threshold():
    pairs = pairwise_duplicate_pairs(_emb(), threshold=0.99)
    found = {(i, j) for i, j, _ in pairs}
    assert (0, 1) in found
    assert (0, 3) not in found


def test_group_duplicates_union_find_chains():
    # 0-1 and 1-2 linked -> all three in one group; 3 alone.
    pairs = [(0, 1, 0.99), (1, 2, 0.99)]
    labels = group_duplicates(4, pairs)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] != labels[0]


def test_group_duplicates_no_pairs_all_singletons():
    labels = group_duplicates(3, [])
    assert len(set(labels)) == 3


def test_find_near_duplicates_high_threshold():
    report = find_near_duplicates(_emb(), threshold=0.99)
    # Only 0 and 1 are within 0.99; 2 and 3 are singletons.
    assert report.is_near_duplicate[0] is True
    assert report.is_near_duplicate[1] is True
    assert report.is_near_duplicate[3] is False
    assert report.group_id[0] == report.group_id[1]
    assert report.nearest_similarity[0] > 0.99


def test_find_near_duplicates_lower_threshold_absorbs_third():
    report = find_near_duplicates(_emb(), threshold=0.9)
    assert report.group_id[0] == report.group_id[1] == report.group_id[2]
    assert report.is_near_duplicate[2] is True
    assert report.is_near_duplicate[3] is False


def test_find_near_duplicates_empty():
    report = find_near_duplicates(np.empty((0, 3)), threshold=0.9)
    assert report.group_id == []


def test_dedup_dataframe_annotates(monkeypatch):
    import pandas as pd

    df = pd.DataFrame(
        {
            "id": ["x1", "x2", "x3"],
            "text": ["hello world", "hello world!", "totally different"],
        }
    )
    mapping = {
        "hello world": [1.0, 0.0],
        "hello world!": [0.999, 0.01],
        "totally different": [0.0, 1.0],
    }
    provider = ArrayProvider(mapping)
    out = dedup_dataframe(df, "text", provider, threshold=0.99)
    assert list(out.columns[-4:]) == [
        "dup_group",
        "is_near_duplicate",
        "nearest_row",
        "nearest_similarity",
    ]
    assert bool(out.loc[0, "is_near_duplicate"]) is True
    assert bool(out.loc[2, "is_near_duplicate"]) is False
    assert out.loc[0, "dup_group"] == out.loc[1, "dup_group"]


# --- blocked search == brute force ------------------------------------------


def _brute_force(embeddings, threshold):
    """The original O(n^2) reference: full matrix + Python pair loop."""
    from embeddings_playground.metrics import cosine_similarity_matrix

    sims = cosine_similarity_matrix(embeddings, embeddings)
    n = len(embeddings)
    np.fill_diagonal(sims, -np.inf)
    pairs = [(i, j, float(sims[i, j])) for i in range(n) for j in range(i + 1, n) if sims[i, j] >= threshold]
    nearest = [int(np.argmax(sims[i])) for i in range(n)]
    nearest_sim = [float(sims[i, nearest[i]]) for i in range(n)]
    return pairs, group_duplicates(n, pairs), nearest, nearest_sim


def _clustered_data(n, dim=24, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(max(2, n // 6), dim))
    base = centers[rng.integers(0, len(centers), size=n)]
    return base + rng.normal(scale=0.35, size=(n, dim))


@pytest.mark.parametrize("n", [1, 2, 7, 97, 250])
@pytest.mark.parametrize("threshold", [0.5, 0.8, 0.95])
@pytest.mark.parametrize("block_size", [1, 16, 64, None])
def test_blocked_search_matches_brute_force(n, threshold, block_size):
    emb = _clustered_data(n, seed=n)
    pairs, groups, nearest, nearest_sim = _brute_force(emb, threshold)

    got_pairs = pairwise_duplicate_pairs(emb, threshold, block_size=block_size)
    assert [(i, j) for i, j, _ in got_pairs] == [(i, j) for i, j, _ in pairs]
    assert [s for _, _, s in got_pairs] == pytest.approx([s for _, _, s in pairs], abs=1e-12)

    report = find_near_duplicates(emb, threshold, block_size=block_size)
    assert report.group_id == groups
    sizes = {g: groups.count(g) for g in groups}
    assert report.is_near_duplicate == [sizes[g] > 1 for g in groups]
    if n > 1:
        assert report.nearest_index == nearest
        assert report.nearest_similarity == pytest.approx(nearest_sim, abs=1e-12)


def test_single_row_has_no_self_match_and_no_minus_infinity():
    report = find_near_duplicates(np.array([[1.0, 0.0]]), 0.9)
    assert report.group_id == [0]
    assert report.is_near_duplicate == [False]
    assert report.nearest_index == [-1]
    assert np.isnan(report.nearest_similarity[0])


def test_block_size_does_not_change_the_answer_on_a_larger_input():
    emb = _clustered_data(1500, dim=32, seed=11)
    a = find_near_duplicates(emb, 0.85, block_size=128)
    b = find_near_duplicates(emb, 0.85, block_size=1500)
    assert a == b
    assert sum(a.is_near_duplicate) > 0


def test_dedup_dataframe_missing_column_is_a_data_error():
    import pandas as pd

    from embeddings_playground.errors import DataError

    df = pd.DataFrame({"id": [1], "text": ["x"]})
    with pytest.raises(DataError, match="Column 'body' not found"):
        dedup_dataframe(df, "body", ArrayProvider({"x": [1.0, 0.0]}))


def test_dedup_dataframe_skips_empty_text_rows():
    import pandas as pd

    df = pd.DataFrame({"text": ["hello world", None, "hello world!", "  "]})
    provider = ArrayProvider({"hello world": [1.0, 0.0], "hello world!": [0.999, 0.01]})
    out = dedup_dataframe(df, "text", provider, threshold=0.99)
    assert out["dup_group"].tolist()[1] == -1 and out["dup_group"].tolist()[3] == -1
    assert out["nearest_row"].tolist() == [2, -1, 0, -1]
    assert out.attrs["skipped_empty"] == 2
    assert bool(out.loc[0, "is_near_duplicate"]) and bool(out.loc[2, "is_near_duplicate"])

"""Tests for near-duplicate detection and thresholding."""

from __future__ import annotations

import numpy as np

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

"""BM25 baseline and tokenisation helpers."""

from __future__ import annotations

import math

import pytest

from embeddings_playground.lexical import BM25, STOPWORDS, content_words, tokenize


def test_tokenize_lowercases_and_splits_on_non_alphanumerics():
    assert tokenize("Hello, World! GPT-4o's  test_case") == [
        "hello", "world", "gpt", "4o", "s", "test", "case",
    ]


def test_content_words_drop_stopwords_and_single_letters():
    assert content_words("How do I stop my code from breaking?") == ["stop", "code", "breaking"]
    assert "the" in STOPWORDS and "please" in STOPWORDS


def test_bm25_idf_matches_the_formula():
    bm25 = BM25.from_texts(["apple banana", "apple cherry", "durian"])
    # idf = ln(1 + (N - n + 0.5) / (n + 0.5)) with N=3
    assert bm25.idf["apple"] == pytest.approx(math.log(1 + 1.5 / 2.5))
    assert bm25.idf["durian"] == pytest.approx(math.log(1 + 2.5 / 1.5))
    assert bm25.idf["durian"] > bm25.idf["apple"]


def test_bm25_score_by_hand():
    bm25 = BM25.from_texts(["apple banana", "apple cherry", "durian"], k1=1.5, b=0.75)
    # doc 0: tf(apple)=1, dl=2, avgdl=5/3
    denom = 1 + 1.5 * (1 - 0.75 + 0.75 * 2 / (5 / 3))
    expected = bm25.idf["apple"] * (1 * 2.5) / denom
    assert bm25.score(["apple"], 0) == pytest.approx(expected)


def test_bm25_rank_and_zero_scores():
    bm25 = BM25.from_texts(["rockets reach orbit", "bread and flour", "orbit orbit orbit"])
    ranked = bm25.rank("orbit", k=2)
    assert [i for i, _ in ranked] == [2, 0]
    assert all(score > 0 for _, score in ranked)
    assert bm25.scores("submarine") == [0.0, 0.0, 0.0]


def test_bm25_empty_corpus_is_safe():
    bm25 = BM25.from_texts([])
    assert bm25.scores("anything") == []
    assert bm25.rank("anything") == []

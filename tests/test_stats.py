"""Paired bootstrap: determinism, interval sanity and verdicts."""

from __future__ import annotations

import numpy as np
import pytest

from embeddings_playground.stats import NOT_DISTINGUISHABLE, paired_bootstrap


def _noisy_pair(seed=3, n=30):
    rng = np.random.default_rng(seed)
    a = rng.random(n)
    b = np.clip(a - 0.05 + rng.normal(scale=0.2, size=n), 0, 1)
    return a, b


def test_deterministic_under_a_seed():
    a, b = _noisy_pair()
    first = paired_bootstrap(a, b, n_resamples=500, seed=7)
    second = paired_bootstrap(a, b, n_resamples=500, seed=7)
    assert first == second
    other = paired_bootstrap(a, b, n_resamples=500, seed=8)
    assert (other.ci_low, other.ci_high) != (first.ci_low, first.ci_high)


def test_interval_brackets_the_point_estimate():
    a, b = _noisy_pair()
    result = paired_bootstrap(a, b, n_resamples=2000, seed=0)
    assert result.diff == pytest.approx(np.mean(a) - np.mean(b))
    assert result.ci_low <= result.diff <= result.ci_high
    assert result.n_queries == 30 and result.n_resamples == 2000


def test_identical_rankings_are_not_distinguishable():
    values = [1.0, 0.5, 0.0, 0.25, 1.0]
    result = paired_bootstrap(values, values, n_resamples=300, seed=1)
    assert result.diff == 0.0
    assert result.ci_low == 0.0 and result.ci_high == 0.0
    assert result.ci_low <= 0.0 <= result.ci_high
    assert result.verdict == NOT_DISTINGUISHABLE
    assert result.p_value == 1.0
    assert not result.significant


def test_clear_winner_is_significant():
    a = [1.0] * 25 + [0.0] * 5
    b = [0.0] * 25 + [1.0] * 5
    result = paired_bootstrap(a, b, n_resamples=2000, seed=0, names=("nim", "bm25"))
    assert result.ci_low > 0
    assert result.verdict == "nim significantly better"
    assert result.significant and result.p_value < 0.01


def test_loser_named_when_b_is_better():
    result = paired_bootstrap([0.0] * 20, [1.0] * 20, n_resamples=200, names=("x", "y"))
    assert result.ci_high < 0
    assert result.verdict == "y significantly better"


def test_small_noisy_gap_is_not_significant():
    a = [1, 0, 1, 0, 1, 0, 1, 0, 1, 1]
    b = [0, 1, 1, 0, 1, 0, 1, 0, 1, 0]
    result = paired_bootstrap(a, b, n_resamples=2000, seed=0)
    assert result.diff == pytest.approx(0.1)
    assert result.verdict == NOT_DISTINGUISHABLE


def test_input_validation():
    with pytest.raises(ValueError):
        paired_bootstrap([1, 2], [1], n_resamples=10)
    with pytest.raises(ValueError):
        paired_bootstrap([], [], n_resamples=10)
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1], confidence=1.5)


def test_to_dict_is_json_friendly():
    import json

    result = paired_bootstrap([1, 0, 1], [0, 0, 1], n_resamples=100, seed=0, metric="recall@1")
    data = json.loads(json.dumps(result.to_dict()))
    assert data["metric"] == "recall@1"
    assert {"diff", "ci_low", "ci_high", "p_value", "verdict", "significant"} <= set(data)

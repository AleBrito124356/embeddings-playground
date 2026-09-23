"""Paired bootstrap confidence intervals for retrieval metric differences.

A bake-off on a few dozen queries produces MRR gaps that are often pure noise.
The paired bootstrap answers "would this gap survive a different sample of
queries?": resample the *queries* with replacement (the same resample for both
systems, which is what "paired" means), recompute the mean difference each
time, and read the 95% interval off the resulting distribution.

If the interval excludes 0 the winner is significantly better on this eval;
if it straddles 0 the two systems are not distinguishable on it -- more (or
harder) queries are needed before declaring a winner.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Sequence, Tuple

import numpy as np

NOT_DISTINGUISHABLE = "not distinguishable on this eval"


@dataclass
class BootstrapResult:
    """Mean difference ``a - b`` of a per-query metric, with a bootstrap CI."""

    metric: str
    a: str
    b: str
    mean_a: float
    mean_b: float
    diff: float
    ci_low: float
    ci_high: float
    confidence: float
    p_value: float
    n_queries: int
    n_resamples: int
    seed: int
    verdict: str

    @property
    def significant(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["significant"] = self.significant
        return data


def bootstrap_mean_diffs(
    diffs: np.ndarray, n_resamples: int = 2000, seed: int = 0, chunk: int = 250
) -> np.ndarray:
    """Means of ``n_resamples`` with-replacement resamples of ``diffs``.

    Done in chunks so memory stays bounded for large eval sets.
    """
    diffs = np.asarray(diffs, dtype=np.float64).ravel()
    n = diffs.size
    rng = np.random.default_rng(seed)
    out = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        out[start : start + size] = diffs[idx].mean(axis=1)
    return out


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
    metric: str = "MRR",
    names: Tuple[str, str] = ("A", "B"),
) -> BootstrapResult:
    """Paired percentile bootstrap of ``mean(a) - mean(b)``.

    ``a`` and ``b`` hold one value per query, in the same query order.
    Deterministic for a given ``seed``. The two-sided p-value is the usual
    bootstrap approximation ``2 * min(P(d* <= 0), P(d* >= 0))``.
    """
    a_arr = np.asarray(a, dtype=np.float64).ravel()
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    if a_arr.shape != b_arr.shape:
        raise ValueError("paired bootstrap needs one value per query for both systems")
    if a_arr.size == 0:
        raise ValueError("paired bootstrap needs at least one query")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")

    diffs = a_arr - b_arr
    means = bootstrap_mean_diffs(diffs, n_resamples=n_resamples, seed=seed)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    p_value = float(min(1.0, 2.0 * min(np.mean(means <= 0), np.mean(means >= 0))))

    name_a, name_b = names
    if low > 0:
        verdict = f"{name_a} significantly better"
    elif high < 0:
        verdict = f"{name_b} significantly better"
    else:
        verdict = NOT_DISTINGUISHABLE

    return BootstrapResult(
        metric=metric,
        a=name_a,
        b=name_b,
        mean_a=float(a_arr.mean()),
        mean_b=float(b_arr.mean()),
        diff=float(diffs.mean()),
        ci_low=float(low),
        ci_high=float(high),
        confidence=confidence,
        p_value=p_value,
        n_queries=int(a_arr.size),
        n_resamples=int(n_resamples),
        seed=int(seed),
        verdict=verdict,
    )

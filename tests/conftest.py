"""Shared test fixtures. No network: embeddings are supplied directly."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

# Make the repo root importable so `import embeddings_playground` works under
# pytest even without `pip install -e .`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ArrayProvider:
    """A fake EmbeddingProvider that returns preset vectors by exact text.

    Lets the duplicate/cluster pipelines run deterministically with no model.
    """

    name = "fake"
    model = "fake-embed"

    def __init__(self, mapping):
        self.mapping = {k: np.asarray(v, dtype=np.float64) for k, v in mapping.items()}
        self.dim = next(iter(self.mapping.values())).shape[0] if self.mapping else 0

    def embed_documents(self, texts):
        return np.vstack([self.mapping[t] for t in texts])

    def embed_queries(self, texts):
        return self.embed_documents(texts)


@pytest.fixture
def blobs():
    """Three well-separated 5-D gaussian blobs of 12 points each."""
    rng = np.random.default_rng(0)
    centers = np.array(
        [[5, 0, 0, 0, 0], [0, 5, 0, 0, 0], [0, 0, 5, 0, 0]], dtype=np.float64
    )
    points = []
    labels = []
    for cid, center in enumerate(centers):
        for _ in range(12):
            points.append(center + rng.normal(scale=0.25, size=5))
            labels.append(cid)
    return np.asarray(points), np.asarray(labels)


@pytest.fixture(autouse=True)
def _wide_console(monkeypatch):
    """rich wraps at 80 columns when not attached to a terminal; widen it so
    assertions on printed tables do not depend on where a line happens to wrap."""
    monkeypatch.setenv("COLUMNS", "200")

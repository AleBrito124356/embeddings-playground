"""The offline ``hash`` provider: deterministic, normalised, lexically sensible."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from embeddings_playground.embed import (
    PROVIDER_CHOICES,
    HashingProvider,
    canonical_provider_name,
    get_provider,
)
from embeddings_playground.errors import UsageError

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEXTS = [
    "Unit tests catch regressions early.",
    "Regression tests catch bugs early in the pipeline.",
    "Saturn's rings are made mostly of ice particles.",
]


def test_registered_under_name_and_aliases():
    assert "hash" in PROVIDER_CHOICES
    for alias in ("hash", "offline", "lexical", "HASH "):
        assert canonical_provider_name(alias) == "hash"
        assert isinstance(get_provider(alias), HashingProvider)


def test_unknown_provider_is_a_usage_error():
    with pytest.raises(UsageError, match="Unknown provider 'bogus'"):
        get_provider("bogus")
    # Still a ValueError for callers that caught the old exception type.
    with pytest.raises(ValueError):
        get_provider("bogus")


def test_shape_and_unit_norm():
    vectors = HashingProvider().embed_documents(TEXTS)
    assert vectors.shape == (3, 1024)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_queries_and_documents_share_one_space():
    provider = HashingProvider()
    assert np.array_equal(provider.embed_queries(TEXTS), provider.embed_documents(TEXTS))


def test_shared_vocabulary_beats_unrelated_text():
    v = HashingProvider().embed_documents(TEXTS)
    related, unrelated = float(v[0] @ v[1]), float(v[0] @ v[2])
    assert related > 0.3
    assert related > unrelated + 0.2


def test_word_pieces_match_across_inflections():
    # The word view sees two different tokens, but the char 3-5-gram view (half
    # the weight) shares most pieces, so "regressions" ~ "regression".
    v = HashingProvider().embed_documents(["regressions", "regression", "volcano"])
    assert v[0] @ v[1] > 0.35
    assert abs(v[0] @ v[2]) < 0.1


def test_stopword_only_text_is_a_zero_vector_not_nan():
    v = HashingProvider().embed_documents(["the of and", "real words here"])
    assert np.all(np.isfinite(v))
    assert np.linalg.norm(v[0]) == 0.0


def test_custom_dimension():
    provider = HashingProvider(dim=64)
    assert provider.model == "hash-ngram-64"
    assert provider.embed_documents(["abc def"]).shape == (1, 64)


def test_writes_no_cache_files(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_PLAYGROUND_CACHE_DIR", str(tmp_path))
    provider = get_provider("hash", use_cache=True)
    provider.embed_documents(TEXTS)
    assert provider.cache is None
    assert list(tmp_path.iterdir()) == []


_CHILD = (
    "import json, sys; sys.path.insert(0, sys.argv[1]);"
    "from embeddings_playground.embed import HashingProvider;"
    "v = HashingProvider().embed_documents(json.loads(sys.argv[2]));"
    "print(v.tobytes().hex())"
)


def test_deterministic_across_processes():
    """Two fresh interpreters (different hash seeds) produce identical bytes."""
    outputs = []
    for seed in ("1", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        proc = subprocess.run(
            [sys.executable, "-c", _CHILD, REPO_ROOT, json.dumps(TEXTS)],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        outputs.append(proc.stdout.strip())
    assert outputs[0] == outputs[1]
    in_process = HashingProvider().embed_documents(TEXTS).tobytes().hex()
    assert outputs[0] == in_process

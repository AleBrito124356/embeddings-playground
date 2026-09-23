"""NIM chat helper (with a fake client) and the cluster-label cache."""

from __future__ import annotations

import json
import types

import pytest

from embeddings_playground.errors import MissingAPIKey, ProviderUnavailable
from embeddings_playground.llm import LabelCache, nim_available, nim_chat


def _client(reply=None, error=None, choices=True):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if error is not None:
            raise error
        if not choices:
            return types.SimpleNamespace(choices=[])
        message = types.SimpleNamespace(content=reply)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )
    return client, calls


def test_nim_chat_returns_stripped_text_and_passes_parameters(monkeypatch):
    monkeypatch.delenv("NIM_MODEL", raising=False)
    client, calls = _client("  Space Science \n")
    assert nim_chat([{"role": "user", "content": "x"}], client=client, max_tokens=9) == "Space Science"
    assert calls[0]["model"] == "meta/llama-3.3-70b-instruct"
    assert calls[0]["max_tokens"] == 9


def test_nim_chat_handles_none_content_and_no_choices():
    assert nim_chat([], client=_client(None)[0]) == ""
    assert nim_chat([], client=_client(choices=False)[0]) == ""


def test_nim_chat_maps_sdk_errors():
    openai = pytest.importorskip("openai")
    exc = openai.RateLimitError.__new__(openai.RateLimitError)
    Exception.__init__(exc, "Error code: 429")
    exc.status_code = 429
    with pytest.raises(ProviderUnavailable, match="rate limit"):
        nim_chat([], client=_client(error=exc)[0])


def test_nim_chat_without_key(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert not nim_available()
    with pytest.raises(MissingAPIKey):
        nim_chat([{"role": "user", "content": "x"}])


def test_label_cache_round_trip_and_corruption(tmp_path):
    path = tmp_path / "labels.json"
    cache = LabelCache(str(path))
    assert cache.get("m", ["a", "b"]) is None
    cache.put("m", ["a", "b"], "Alpha Beta")
    cache.flush()
    assert LabelCache(str(path)).get("m", ["a", "b"]) == "Alpha Beta"
    assert LabelCache(str(path)).get("other-model", ["a", "b"]) is None
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 1
    path.write_text("{broken", encoding="utf-8")
    assert LabelCache(str(path)).get("m", ["a", "b"]) is None

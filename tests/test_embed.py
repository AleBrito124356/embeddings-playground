"""Provider layer: cache semantics, NIM batching/errors, Ollama over HTTP,
sentence-transformers via a fake module. Nothing here touches the network:
NIM gets a fake client and Ollama a stub server on an ephemeral 127.0.0.1 port.
"""

from __future__ import annotations

import http.server
import json
import os
import socket
import sys
import threading
import types
from typing import List

import numpy as np
import pytest

from embeddings_playground import embed
from embeddings_playground.embed import (
    PASSAGE,
    QUERY,
    EmbeddingCache,
    EmbeddingProvider,
    NIMProvider,
    OllamaProvider,
    SentenceTransformerProvider,
    get_provider,
    map_openai_error,
)
from embeddings_playground.errors import MissingAPIKey, ProviderUnavailable

FORBIDDEN_PORTS = {8765, 9876, 11434}  # the owner's live tools / a real Ollama


@pytest.fixture(autouse=True)
def _cache_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_PLAYGROUND_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    for var in ("NIM_EMBED_MODEL", "OLLAMA_EMBED_MODEL", "OLLAMA_HOST", "ST_EMBED_MODEL"):
        monkeypatch.delenv(var, raising=False)


# ---------------------------------------------------------------------------
# Cache semantics with a counting provider
# ---------------------------------------------------------------------------


class CountingProvider(EmbeddingProvider):
    """Deterministic fake that records every text sent to _embed_raw."""

    name = "counting"

    def __init__(self, model="count-v1", use_cache=True, fail_after=None):
        super().__init__(use_cache=use_cache)
        self.model = model
        self.seen: List[tuple] = []
        self.fail_after = fail_after
        self._init_cache()

    def _embed_raw(self, texts, input_type):
        if self.fail_after is not None and len(self.seen) >= self.fail_after:
            raise ProviderUnavailable("simulated outage")
        self.seen.extend((t, input_type) for t in texts)
        return np.array([[len(t), float(input_type == QUERY), 1.0] for t in texts])


def test_cache_miss_then_hit_calls_raw_only_for_misses():
    p = CountingProvider()
    first = p.embed_documents(["a", "bb"])
    assert p.seen == [("a", PASSAGE), ("bb", PASSAGE)]

    q = CountingProvider()  # fresh instance, same namespace -> reads the file
    again = q.embed_documents(["a", "bb", "ccc"])
    assert q.seen == [("ccc", PASSAGE)]
    assert np.array_equal(again[:2], first)
    assert q.raw_calls == 1


def test_cache_is_keyed_by_input_type():
    p = CountingProvider()
    p.embed_documents(["same text"])
    p.embed_queries(["same text"])
    assert p.seen == [("same text", PASSAGE), ("same text", QUERY)]


def test_cache_is_namespaced_by_provider_and_model(tmp_path):
    CountingProvider(model="model-a").embed_documents(["x"])
    other = CountingProvider(model="model-b")
    other.embed_documents(["x"])
    assert other.seen == [("x", PASSAGE)]  # different model -> different file
    files = sorted(os.listdir(tmp_path / "cache" / "embeddings"))
    assert files == ["counting__model-a.json", "counting__model-b.json"]


def test_no_cache_flag_bypasses_disk(tmp_path):
    p = CountingProvider(use_cache=False)
    p.embed_documents(["x"])
    p.embed_documents(["x"])
    assert p.seen == [("x", PASSAGE), ("x", PASSAGE)]
    assert not (tmp_path / "cache").exists()


def test_duplicate_texts_are_embedded_once():
    p = CountingProvider(use_cache=False)
    out = p.embed_documents(["dup", "dup", "other", "dup"])
    assert p.seen == [("dup", PASSAGE), ("other", PASSAGE)]
    assert out.shape == (4, 3) and np.array_equal(out[0], out[3])


def test_corrupt_cache_file_is_recovered(tmp_path):
    folder = tmp_path / "cache" / "embeddings"
    folder.mkdir(parents=True)
    (folder / "counting__count-v1.json").write_text("{not json", encoding="utf-8")
    p = CountingProvider()
    p.embed_documents(["x"])
    assert p.seen == [("x", PASSAGE)]
    data = json.loads((folder / "counting__count-v1.json").read_text(encoding="utf-8"))
    assert len(data) == 1  # rewritten as valid JSON


def test_partial_progress_is_cached_when_a_chunk_fails():
    p = CountingProvider(fail_after=2)
    p.cache_chunk_size = 2
    with pytest.raises(ProviderUnavailable):
        p.embed_documents(["a", "b", "c", "d"])
    resumed = CountingProvider()
    resumed.embed_documents(["a", "b", "c", "d"])
    assert resumed.seen == [("c", PASSAGE), ("d", PASSAGE)]  # a, b survived


def test_empty_input_returns_empty_matrix():
    assert CountingProvider().embed_documents([]).shape[0] == 0


def test_cache_class_round_trip(tmp_path):
    cache = EmbeddingCache("unit")
    assert cache.get("t", PASSAGE) is None
    cache.put("t", PASSAGE, [1.0, 2.0])
    cache.flush()
    assert EmbeddingCache("unit").get("t", PASSAGE).tolist() == [1.0, 2.0]


# ---------------------------------------------------------------------------
# NVIDIA NIM with a fake OpenAI client
# ---------------------------------------------------------------------------


class FakeNIMClient:
    """Records embeddings.create calls; returns items in *reversed* order."""

    def __init__(self, error=None):
        self.calls = []
        outer = self

        class _Embeddings:
            def create(self, **kwargs):
                outer.calls.append(kwargs)
                if error is not None:
                    raise error
                items = [
                    types.SimpleNamespace(index=i, embedding=[float(len(t)), float(i), 1.0])
                    for i, t in enumerate(kwargs["input"])
                ]
                return types.SimpleNamespace(data=list(reversed(items)))

        self.embeddings = _Embeddings()


def test_nim_batches_of_50_with_input_type_and_truncate():
    client = FakeNIMClient()
    provider = NIMProvider(client=client, use_cache=False)
    texts = [f"text {i}" for i in range(120)]
    out = provider.embed_documents(texts)
    assert [len(c["input"]) for c in client.calls] == [50, 50, 20]
    assert all(c["extra_body"] == {"input_type": "passage", "truncate": "END"} for c in client.calls)
    assert all(c["model"] == "nvidia/nv-embedqa-e5-v5" for c in client.calls)
    assert all(c["encoding_format"] == "float" for c in client.calls)
    # Response items came back reversed; they must be re-ordered by .index.
    assert out[:3, 1].tolist() == [0.0, 1.0, 2.0]
    provider.embed_queries(["q"])
    assert client.calls[-1]["extra_body"]["input_type"] == "query"


def test_nim_model_from_env(monkeypatch):
    monkeypatch.setenv("NIM_EMBED_MODEL", "nvidia/other-embed")
    client = FakeNIMClient()
    NIMProvider(client=client, use_cache=False).embed_documents(["x"])
    assert client.calls[0]["model"] == "nvidia/other-embed"


def test_nim_without_key_fails_only_on_a_cache_miss():
    # Fill the cache through a fake client...
    NIMProvider(client=FakeNIMClient()).embed_documents(["cached text"])
    # ...then a keyless provider serves it without ever building a client.
    keyless = NIMProvider()
    assert keyless.embed_documents(["cached text"]).shape == (1, 3)
    with pytest.raises(MissingAPIKey):
        keyless.embed_documents(["not cached"])


def _sdk_error(name, status=None, message="boom"):
    openai = pytest.importorskip("openai")
    cls = getattr(openai, name)
    exc = cls.__new__(cls)
    Exception.__init__(exc, message)
    if status is not None:
        exc.status_code = status
    return exc


@pytest.mark.parametrize(
    "name, status, needle",
    [
        ("AuthenticationError", 401, "rejected the API key"),
        ("PermissionDeniedError", 403, "refused access"),
        ("NotFoundError", 404, "does not know model"),
        ("RateLimitError", 429, "rate limit"),
        ("APIConnectionError", None, "Could not reach"),
        ("APITimeoutError", None, "timed out"),
        ("InternalServerError", 500, "HTTP 500"),
    ],
)
def test_nim_sdk_errors_become_provider_unavailable(name, status, needle):
    provider = NIMProvider(client=FakeNIMClient(error=_sdk_error(name, status)), use_cache=False)
    with pytest.raises(ProviderUnavailable) as info:
        provider.embed_documents(["x"])
    assert needle in str(info.value)
    assert "--provider hash" in str(info.value)


def test_map_openai_error_unknown_exception():
    err = map_openai_error(RuntimeError("weird"), "NVIDIA NIM", "m")
    assert "request failed (RuntimeError): weird" in str(err)


def test_nim_missing_openai_package_is_friendly(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-dummy-offline")
    monkeypatch.setitem(sys.modules, "openai", None)  # makes `import openai` fail
    with pytest.raises(ProviderUnavailable, match=r"embeddings-playground\[nim\]"):
        NIMProvider(use_cache=False).embed_documents(["x"])


# ---------------------------------------------------------------------------
# Ollama against a stub HTTP server on 127.0.0.1:<ephemeral>
# ---------------------------------------------------------------------------


class _StubOllama(http.server.BaseHTTPRequestHandler):
    mode = "ok"
    requests: List[dict] = []

    def do_POST(self):  # noqa: N802 - http.server API
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append({"path": self.path, "body": body})
        mode = type(self).mode
        if mode == "404":
            self._reply(404, {"error": f"model '{body['model']}' not found"})
        elif mode == "500":
            self._reply(500, {"error": "boom"})
        elif mode == "empty":
            self._reply(200, {"embeddings": []})
        elif mode == "short":
            self._reply(200, {"embeddings": [[1.0, 0.0]]})
        elif mode == "html":
            data = b"<html>not json</html>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            vectors = [[float(len(t)), float(i), 1.0] for i, t in enumerate(body["input"])]
            self._reply(200, {"model": body["model"], "embeddings": vectors})

    def _reply(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # keep test output clean
        pass


@pytest.fixture
def ollama_stub():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubOllama)
    host, port = server.server_address
    assert host == "127.0.0.1" and port not in FORBIDDEN_PORTS
    _StubOllama.mode = "ok"
    _StubOllama.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_ollama_nomic_prefixes_and_batching(ollama_stub):
    provider = OllamaProvider(host=ollama_stub, use_cache=False, batch_size=2)
    docs = provider.embed_documents(["a", "bb", "ccc"])
    provider.embed_queries(["q"])
    reqs = _StubOllama.requests
    assert [r["path"] for r in reqs] == ["/api/embed"] * 3
    assert reqs[0]["body"] == {
        "model": "nomic-embed-text",
        "input": ["search_document: a", "search_document: bb"],
    }
    assert reqs[1]["body"]["input"] == ["search_document: ccc"]
    assert reqs[2]["body"]["input"] == ["search_query: q"]
    assert docs.shape == (3, 3)


def test_ollama_other_models_get_no_prefix(ollama_stub, monkeypatch):
    monkeypatch.setenv("OLLAMA_EMBED_MODEL", "mxbai-embed-large")
    OllamaProvider(host=ollama_stub, use_cache=False).embed_documents(["plain"])
    assert _StubOllama.requests[0]["body"] == {"model": "mxbai-embed-large", "input": ["plain"]}


@pytest.mark.parametrize(
    "mode, needle",
    [
        ("empty", "returned no embeddings"),
        ("404", "ollama pull nomic-embed-text"),
        ("500", "HTTP 500"),
        ("short", "1 embeddings for 2 inputs"),
        ("html", "not JSON"),
    ],
)
def test_ollama_bad_answers_become_provider_unavailable(ollama_stub, mode, needle):
    _StubOllama.mode = mode
    with pytest.raises(ProviderUnavailable, match=needle):
        OllamaProvider(host=ollama_stub, use_cache=False).embed_documents(["a", "b"])


def test_ollama_connection_refused_is_provider_unavailable():
    with socket.socket() as sock:  # grab a free port, then free it again
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    assert port not in FORBIDDEN_PORTS
    provider = OllamaProvider(host=f"http://127.0.0.1:{port}", use_cache=False, timeout=5)
    with pytest.raises(ProviderUnavailable, match="Could not reach Ollama"):
        provider.embed_documents(["x"])


# ---------------------------------------------------------------------------
# sentence-transformers via a fake module
# ---------------------------------------------------------------------------


def _fake_st_module(fail_load=False):
    module = types.ModuleType("sentence_transformers")

    class SentenceTransformer:
        loaded = []

        def __init__(self, name):
            if fail_load:
                raise OSError("We couldn't connect to 'https://huggingface.co'")
            SentenceTransformer.loaded.append(name)

        def encode(self, texts, normalize_embeddings=False):
            return np.array([[len(t), 0.5] for t in texts], dtype=np.float32)

    module.SentenceTransformer = SentenceTransformer
    return module


def test_sentence_transformers_path_with_fake_module(monkeypatch):
    module = _fake_st_module()
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    provider = get_provider("st", use_cache=False)
    assert isinstance(provider, SentenceTransformerProvider)
    assert module.SentenceTransformer.loaded == ["sentence-transformers/all-MiniLM-L6-v2"]
    out = provider.embed_documents(["abc", "de"])
    assert out.dtype == np.float64 and out.tolist() == [[3.0, 0.5], [2.0, 0.5]]
    # Symmetric model: queries embed exactly like documents.
    assert np.array_equal(provider.embed_queries(["abc"]), out[:1])


def test_sentence_transformers_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ProviderUnavailable, match="not installed"):
        get_provider("st")


def test_sentence_transformers_download_failure(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", _fake_st_module(fail_load=True))
    with pytest.raises(ProviderUnavailable, match="could not load"):
        get_provider("local")


def test_cache_root_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_PLAYGROUND_CACHE_DIR", str(tmp_path / "elsewhere"))
    assert embed.cache_dir() == os.path.join(str(tmp_path / "elsewhere"), "embeddings")
    monkeypatch.delenv("EMBEDDINGS_PLAYGROUND_CACHE_DIR")
    monkeypatch.chdir(tmp_path)
    assert embed.cache_root() == os.path.join(str(tmp_path), ".cache")

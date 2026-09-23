"""Embedding providers behind one interface, with on-disk caching.

Four backends are supported:

* ``nim``  -- NVIDIA NIM cloud, model ``nvidia/nv-embedqa-e5-v5``. This is a
  retrieval model that distinguishes queries from passages, so we pass the
  correct ``input_type`` on every call. Needs ``NVIDIA_API_KEY`` and the
  ``openai`` package (``pip install "embeddings-playground[nim]"``).
* ``ollama`` -- a local Ollama server, model ``nomic-embed-text``. nomic is
  asymmetric too, so we prefix documents and queries with its task prefixes.
* ``st`` -- local ``sentence-transformers`` (optional import; reported as
  unavailable if the package is not installed).
* ``hash`` -- a deterministic, fully offline hashing embedding (word 1-2-grams
  plus character 3-5-grams, projected to a dense vector). No network, no model
  download, no key. It is a *lexical/subword* baseline, not a semantic model:
  it matches shared words and word pieces, not meaning.

Every cached provider stores vectors on disk keyed by the text, the input type
and the model, so re-running search/cluster/compare only embeds texts it has
not seen before -- a fully cached NIM run needs no API key and makes no call.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .errors import (
    NIM_SIGNUP_MESSAGE,
    MissingAPIKey,
    ProviderUnavailable,
    UsageError,
)

QUERY = "query"
PASSAGE = "passage"

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"


def cache_root() -> str:
    """Root folder for every on-disk cache (embeddings and NIM cluster labels).

    ``EMBEDDINGS_PLAYGROUND_CACHE_DIR`` wins; otherwise ``./.cache`` relative to
    the current working directory (the repo root when you run ``python cli.py``
    from a checkout, exactly as before packaging).
    """
    return os.getenv("EMBEDDINGS_PLAYGROUND_CACHE_DIR") or os.path.join(os.getcwd(), ".cache")


def cache_dir() -> str:
    """Folder holding one JSON vector cache per provider/model."""
    return os.path.join(cache_root(), "embeddings")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


class EmbeddingCache:
    """A tiny JSON-backed cache: sha256(input_type + text) -> vector.

    A corrupt or unreadable cache file is treated as empty (and overwritten on
    the next flush) instead of crashing the run.
    """

    def __init__(self, namespace: str) -> None:
        self.path = os.path.join(cache_dir(), f"{namespace}.json")
        self._store: Dict[str, List[float]] = {}
        self._dirty = False
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    self._store = loaded
            except (ValueError, OSError):
                self._store = {}

    @staticmethod
    def _key(text: str, input_type: str) -> str:
        digest = hashlib.sha256(f"{input_type}\x00{text}".encode("utf-8"))
        return digest.hexdigest()

    def __len__(self) -> int:
        return len(self._store)

    def get(self, text: str, input_type: str) -> Optional[np.ndarray]:
        hit = self._store.get(self._key(text, input_type))
        return np.asarray(hit, dtype=np.float64) if hit is not None else None

    def put(self, text: str, input_type: str, vector: Sequence[float]) -> None:
        self._store[self._key(text, input_type)] = [float(x) for x in vector]
        self._dirty = True

    def flush(self) -> None:
        if not self._dirty:
            return
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self._store, fh)
        os.replace(tmp, self.path)  # atomic: an interrupted write never corrupts it
        self._dirty = False


class EmbeddingProvider(ABC):
    """Common interface. Subclasses implement ``_embed_raw`` only."""

    name: str = "base"
    model: str = ""
    #: Whether vectors are worth caching on disk (False for providers that are
    #: cheaper to recompute than to read back from JSON).
    cacheable: bool = True
    #: Misses are embedded in chunks of this size and written to the cache after
    #: each chunk, so a failure halfway through keeps the work already paid for.
    cache_chunk_size: int = 256

    def __init__(self, use_cache: bool = True) -> None:
        self.cache: Optional[EmbeddingCache] = None
        self._use_cache = use_cache and self.cacheable
        self.dim: Optional[int] = None
        #: Number of texts actually sent to ``_embed_raw`` (cache misses).
        self.raw_calls = 0

    def _init_cache(self) -> None:
        if self._use_cache and self.cache is None:
            self.cache = EmbeddingCache(f"{self.name}__{_slug(self.model)}")

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed passages/documents (uses the passage input type)."""
        return self._embed(list(texts), PASSAGE)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Embed queries (uses the query input type)."""
        return self._embed(list(texts), QUERY)

    def _embed(self, texts: List[str], input_type: str) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dim or 0), dtype=np.float64)

        results: List[Optional[np.ndarray]] = [None] * len(texts)
        missing_idx: List[int] = []
        if self.cache is not None:
            for i, text in enumerate(texts):
                cached = self.cache.get(text, input_type)
                if cached is None:
                    missing_idx.append(i)
                else:
                    results[i] = cached
        else:
            missing_idx = list(range(len(texts)))

        if missing_idx:
            # Embed each distinct missing text once (duplicates are common in
            # dedup inputs), in chunks so partial progress survives a failure.
            unique_missing = list(dict.fromkeys(texts[i] for i in missing_idx))
            fresh: Dict[str, np.ndarray] = {}
            chunk = max(1, int(self.cache_chunk_size))
            try:
                for start in range(0, len(unique_missing), chunk):
                    batch = unique_missing[start : start + chunk]
                    vectors = np.asarray(self._embed_raw(batch, input_type), dtype=np.float64)
                    if vectors.ndim != 2 or vectors.shape[0] != len(batch):
                        got = vectors.shape[0] if vectors.ndim else 0
                        raise ProviderUnavailable(
                            f"{self.name} returned {got} vectors for {len(batch)} texts."
                        )
                    self.raw_calls += len(batch)
                    for text, vector in zip(batch, vectors):
                        fresh[text] = vector
                        if self.cache is not None:
                            self.cache.put(text, input_type, vector)
            finally:
                if self.cache is not None:
                    self.cache.flush()
            for i in missing_idx:
                results[i] = fresh[texts[i]]

        matrix = np.vstack([np.asarray(r, dtype=np.float64) for r in results])
        self.dim = matrix.shape[1]
        return matrix

    @abstractmethod
    def _embed_raw(self, texts: List[str], input_type: str) -> np.ndarray:
        """Embed a list of texts with no caching. Returns (len(texts), dim).

        Concrete providers override this; ``@abstractmethod`` enforces that.
        """


# ---------------------------------------------------------------------------
# NVIDIA NIM
# ---------------------------------------------------------------------------


def map_openai_error(exc: BaseException, service: str, model: str) -> ProviderUnavailable:
    """Translate an ``openai`` SDK exception into an actionable message.

    Dispatches on the class name and ``status_code`` rather than ``isinstance``
    so it keeps working across SDK versions.
    """
    kind = type(exc).__name__
    status = getattr(exc, "status_code", None)
    text = str(exc).strip()
    detail = text.splitlines()[0] if text else kind
    offline_hint = "Or run offline: --provider hash, --provider ollama or --provider st."
    if kind == "AuthenticationError" or status == 401:
        msg = (
            f"{service} rejected the API key (HTTP 401). Check NVIDIA_API_KEY in .env "
            "or your environment -- it should start with 'nvapi-'. Generate a new one at "
            "https://build.nvidia.com if it was revoked."
        )
    elif kind == "PermissionDeniedError" or status == 403:
        msg = f"{service} refused access to model '{model}' (HTTP 403). Your key may not include it."
    elif kind == "NotFoundError" or status == 404:
        msg = (
            f"{service} does not know model '{model}' (HTTP 404). Check NIM_EMBED_MODEL / "
            "NIM_MODEL against the catalog at https://build.nvidia.com."
        )
    elif kind == "RateLimitError" or status == 429:
        msg = (
            f"{service} rate limit reached (HTTP 429). Wait a minute and rerun: every vector "
            "embedded so far is cached, so the rerun resumes where this one stopped."
        )
    elif kind == "APITimeoutError":
        msg = f"{service} timed out. Check your connection and rerun (finished batches are cached)."
    elif kind == "APIConnectionError":
        msg = (
            f"Could not reach {service} at {NIM_BASE_URL}. Check your network or proxy "
            "settings and rerun (finished batches are cached)."
        )
    elif status is not None:
        msg = f"{service} returned HTTP {status}: {detail}"
    else:
        msg = f"{service} request failed ({kind}): {detail}"
    return ProviderUnavailable(f"{msg}\n{offline_hint}")


def openai_error_types() -> tuple:
    """The ``openai`` base exception class(es) to catch, or () if not installed."""
    try:
        import openai

        return (openai.OpenAIError,)
    except Exception:  # pragma: no cover - openai missing
        return ()


def make_nim_client(api_key: Optional[str] = None):
    """Build an OpenAI-compatible client for NIM, with friendly failures."""
    api_key = api_key or os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise MissingAPIKey(NIM_SIGNUP_MESSAGE)
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ProviderUnavailable(
            "The NIM provider needs the `openai` package: "
            'pip install "embeddings-playground[nim]" (or pip install openai).'
        ) from exc
    return OpenAI(base_url=NIM_BASE_URL, api_key=api_key)


class NIMProvider(EmbeddingProvider):
    """NVIDIA NIM embeddings (OpenAI-compatible endpoint).

    The HTTP client is created lazily, on the first cache miss. A run whose
    texts are all cached therefore needs neither a key nor the network.
    """

    name = "nim"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        use_cache: bool = True,
        batch_size: int = 50,
        client: Any = None,
    ) -> None:
        super().__init__(use_cache=use_cache)
        self.model = model or os.getenv("NIM_EMBED_MODEL", "nvidia/nv-embedqa-e5-v5")
        self.batch_size = batch_size
        self._api_key = api_key
        self._client = client
        self._init_cache()

    @property
    def client(self):
        if self._client is None:
            self._client = make_nim_client(self._api_key)
        return self._client

    def _embed_raw(self, texts: List[str], input_type: str) -> np.ndarray:
        client = self.client  # raises MissingAPIKey / ProviderUnavailable
        errors = openai_error_types()
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            try:
                response = client.embeddings.create(
                    input=batch,
                    model=self.model,
                    encoding_format="float",
                    extra_body={"input_type": input_type, "truncate": "END"},
                )
            except errors as exc:  # type: ignore[misc]
                raise map_openai_error(exc, "NVIDIA NIM", self.model) from exc
            # The API returns an index per item; sort so order never depends on it.
            ordered = sorted(response.data, key=lambda d: d.index)
            vectors.extend(item.embedding for item in ordered)
        return np.asarray(vectors, dtype=np.float64)


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------


class OllamaProvider(EmbeddingProvider):
    """Local Ollama embeddings via its HTTP API (``POST /api/embed``)."""

    name = "ollama"

    # nomic-embed-text is asymmetric and expects task prefixes.
    _PREFIX = {QUERY: "search_query: ", PASSAGE: "search_document: "}

    def __init__(
        self,
        model: Optional[str] = None,
        host: Optional[str] = None,
        use_cache: bool = True,
        timeout: float = 60.0,
        batch_size: int = 64,
    ) -> None:
        super().__init__(use_cache=use_cache)
        self.model = model or os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.batch_size = batch_size
        self._init_cache()

    def _add_prefix(self, texts: List[str], input_type: str) -> List[str]:
        prefix = self._PREFIX.get(input_type, "")
        if self.model.startswith("nomic-embed-text"):
            return [prefix + t for t in texts]
        return list(texts)

    def _embed_raw(self, texts: List[str], input_type: str) -> np.ndarray:
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._post(texts[start : start + self.batch_size], input_type))
        return np.asarray(vectors, dtype=np.float64)

    def _post(self, texts: List[str], input_type: str) -> List[List[float]]:
        import requests

        payload = {"model": self.model, "input": self._add_prefix(texts, input_type)}
        url = f"{self.host}/api/embed"
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise ProviderUnavailable(
                f"Could not reach Ollama at {self.host}. Is it running (`ollama serve`)? "
                f"Set OLLAMA_HOST if it listens elsewhere. ({type(exc).__name__})"
            ) from exc
        if response.status_code == 404:
            raise ProviderUnavailable(
                f"Ollama does not have model '{self.model}'. Pull it first with "
                f"`ollama pull {self.model}`."
            )
        if response.status_code >= 400:
            raise ProviderUnavailable(
                f"Ollama returned HTTP {response.status_code} for model '{self.model}': "
                f"{response.text[:200]}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderUnavailable(
                f"Ollama at {self.host} answered with something that is not JSON."
            ) from exc
        embeddings = data.get("embeddings") if isinstance(data, dict) else None
        if not embeddings:
            raise ProviderUnavailable(
                f"Ollama returned no embeddings for model '{self.model}'. "
                f"Pull it first with `ollama pull {self.model}`."
            )
        if len(embeddings) != len(texts):
            raise ProviderUnavailable(
                f"Ollama returned {len(embeddings)} embeddings for {len(texts)} inputs."
            )
        return embeddings


# ---------------------------------------------------------------------------
# sentence-transformers
# ---------------------------------------------------------------------------


class SentenceTransformerProvider(EmbeddingProvider):
    """Local sentence-transformers model. Optional dependency."""

    name = "st"

    def __init__(
        self,
        model: Optional[str] = None,
        use_cache: bool = True,
    ) -> None:
        super().__init__(use_cache=use_cache)
        self.model = model or os.getenv(
            "ST_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ProviderUnavailable(
                "sentence-transformers is not installed. Install it with "
                '`pip install "embeddings-playground[st]"` or pick another provider '
                "(--provider hash runs offline with no install)."
            ) from exc
        try:
            self._model = SentenceTransformer(self.model)
        except Exception as exc:  # download / file errors come in many types
            first = str(exc).splitlines()[0] if str(exc) else ""
            raise ProviderUnavailable(
                f"sentence-transformers could not load '{self.model}': "
                f"{type(exc).__name__}: {first}"
            ) from exc
        self._init_cache()

    def _embed_raw(self, texts: List[str], input_type: str) -> np.ndarray:
        # MiniLM-style models are symmetric, so input_type is ignored here.
        vectors = self._model.encode(list(texts), normalize_embeddings=False)
        return np.asarray(vectors, dtype=np.float64)


# ---------------------------------------------------------------------------
# Offline hashing embedding
# ---------------------------------------------------------------------------

_U64 = np.uint64


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """Vectorised SplitMix64 finaliser: a fast, well-mixed, platform-independent
    uint64 -> uint64 hash (pure integer arithmetic, so no NumPy RNG stream
    that could change between NumPy versions)."""
    with np.errstate(over="ignore"):
        z = x + _U64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> _U64(30))) * _U64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> _U64(27))) * _U64(0x94D049BB133111EB)
        return z ^ (z >> _U64(31))


def _strip_stopwords(text: str) -> str:
    from .lexical import content_words

    return " ".join(content_words(text))


class HashingProvider(EmbeddingProvider):
    """Deterministic offline embedding: hashed n-grams -> sparse random projection.

    1. Stopwords are dropped, then two ``HashingVectorizer`` views count word
       1-2-grams and ``char_wb`` 3-5-grams into a 2**20-slot sparse space
       (MurmurHash3 with a fixed seed -- identical on every machine).
    2. Counts are damped with sublinear tf (``1 + log tf``) and each view is
       L2-normalised, so whole words and word pieces weigh the same.
    3. Each hashed feature is spread over ``nnz_per_feature`` of the ``dim``
       output coordinates with +/-1 signs chosen by SplitMix64 -- a sparse
       Johnson-Lindenstrauss projection that needs no stored matrix.
    4. The dense result is L2-normalised.

    Stateless (no fitting, no IDF), so a query and a corpus embedded in
    different processes land in the same space. Why 1024 dimensions: n-gram
    vectors are almost orthogonal (typical cosine ~0.02) and projection noise
    shrinks like 1/sqrt(dim); on the bundled corpus the RMS error against the
    exact n-gram cosine is ~0.05 at 384-d and ~0.03 at 1024-d.

    What it is *not*: a semantic model. "car" and "automobile" share nothing
    here. Use it to run everything offline, as a lexical baseline in the
    bake-off, and for near-duplicate detection of lightly reworded text.
    """

    name = "hash"
    cacheable = False  # recomputing is faster than a JSON round-trip

    N_FEATURES = 2**20
    WORD_SEED = 0x5EED0001
    CHAR_SEED = 0x5EED0002
    BATCH = 2048

    def __init__(
        self,
        model: Optional[str] = None,
        use_cache: bool = True,
        dim: int = 1024,
        nnz_per_feature: int = 4,
    ) -> None:
        super().__init__(use_cache=use_cache)
        if dim < 8 or nnz_per_feature < 1:
            raise UsageError("hash provider needs dim >= 8 and nnz_per_feature >= 1")
        self.dim_out = int(dim)
        self.nnz = int(nnz_per_feature)
        self.model = model or f"hash-ngram-{self.dim_out}"
        from sklearn.feature_extraction.text import HashingVectorizer

        common: Dict[str, Any] = dict(
            n_features=self.N_FEATURES,
            alternate_sign=False,
            norm=None,
            preprocessor=_strip_stopwords,
            dtype=np.float64,
        )
        self._views = [
            (
                HashingVectorizer(
                    analyzer="word", ngram_range=(1, 2), token_pattern=r"\S+", **common
                ),
                self.WORD_SEED,
            ),
            (HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), **common), self.CHAR_SEED),
        ]

    def _project(self, X, seed: int) -> np.ndarray:
        import scipy.sparse as sp

        coo = X.tocoo()
        s = self.nnz
        if coo.nnz == 0:
            return np.zeros((X.shape[0], self.dim_out), dtype=np.float64)
        feats = np.repeat(coo.col.astype(np.uint64), s)
        slots = np.tile(np.arange(s, dtype=np.uint64), coo.nnz)
        with np.errstate(over="ignore"):
            h = _splitmix64(feats * _U64(s) + slots + (_U64(seed) << _U64(32)))
        cols = (h % _U64(self.dim_out)).astype(np.intp)
        signs = np.where((h >> _U64(40)) & _U64(1), 1.0, -1.0) / math.sqrt(s)
        rows = np.repeat(coo.row, s)
        vals = np.repeat(coo.data, s) * signs
        shape = (X.shape[0], self.dim_out)
        return sp.coo_matrix((vals, (rows, cols)), shape=shape).toarray()

    def _embed_block(self, texts: List[str]) -> np.ndarray:
        import scipy.sparse as sp

        out = np.zeros((len(texts), self.dim_out), dtype=np.float64)
        for vectorizer, seed in self._views:
            X = vectorizer.transform(texts).tocsr()
            X.data = 1.0 + np.log(X.data)  # sublinear tf
            norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
            norms[norms == 0] = 1.0
            X = sp.diags(1.0 / norms) @ X
            out += math.sqrt(0.5) * self._project(X, seed)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12)

    def _embed_raw(self, texts: List[str], input_type: str) -> np.ndarray:
        # Symmetric: queries and passages share one space.
        blocks = [
            self._embed_block(texts[i : i + self.BATCH]) for i in range(0, len(texts), self.BATCH)
        ]
        return np.vstack(blocks) if blocks else np.empty((0, self.dim_out))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_FACTORY = {
    "nim": NIMProvider,
    "nvidia": NIMProvider,
    "ollama": OllamaProvider,
    "st": SentenceTransformerProvider,
    "sentence-transformers": SentenceTransformerProvider,
    "local": SentenceTransformerProvider,
    "hash": HashingProvider,
    "offline": HashingProvider,
    "lexical": HashingProvider,
}

PROVIDER_CHOICES = ["nim", "ollama", "st", "hash"]

_CANONICAL = {
    "nvidia": "nim",
    "sentence-transformers": "st",
    "local": "st",
    "offline": "hash",
    "lexical": "hash",
}


def canonical_provider_name(name: str) -> str:
    """Map an alias (``offline``, ``nvidia``...) to its canonical name."""
    key = name.lower().strip()
    if key not in _FACTORY:
        raise UsageError(
            f"Unknown provider '{name}'. Choose one of: {', '.join(PROVIDER_CHOICES)} "
            f"(aliases: {', '.join(sorted(_CANONICAL))})."
        )
    return _CANONICAL.get(key, key)


def get_provider(name: str, use_cache: bool = True, **kwargs: Any) -> EmbeddingProvider:
    """Instantiate a provider by name (aliases accepted). Raises on unknown names."""
    key = canonical_provider_name(name)
    return _FACTORY[key](use_cache=use_cache, **kwargs)

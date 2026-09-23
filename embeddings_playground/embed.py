"""Embedding providers behind one interface, with on-disk caching.

Three backends are supported:

* ``nim``  -- NVIDIA NIM cloud, model ``nvidia/nv-embedqa-e5-v5``. This is a
  retrieval model that distinguishes queries from passages, so we pass the
  correct ``input_type`` on every call.
* ``ollama`` -- a local Ollama server, model ``nomic-embed-text``. nomic is
  asymmetric too, so we prefix documents and queries with its task prefixes.
* ``st`` -- local ``sentence-transformers`` (optional import; skipped cleanly
  if the package is not installed).

Every provider caches embeddings on disk keyed by the text, the input type and
the model, so re-running search/cluster/compare is instant and does not spend
API calls.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

import numpy as np

from .errors import NIM_SIGNUP_MESSAGE, MissingAPIKey, ProviderUnavailable


def cache_dir() -> str:
    """Where vectors are cached.

    ``EMBEDDINGS_PLAYGROUND_CACHE_DIR`` wins; otherwise ``./.cache/embeddings``
    relative to the current working directory (the repo root when you run
    ``python cli.py`` from a checkout, exactly as before packaging).
    """
    return os.getenv("EMBEDDINGS_PLAYGROUND_CACHE_DIR") or os.path.join(
        os.getcwd(), ".cache", "embeddings"
    )


QUERY = "query"
PASSAGE = "passage"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


class EmbeddingCache:
    """A tiny JSON-backed cache: sha256(input_type + text) -> vector."""

    def __init__(self, namespace: str) -> None:
        self.path = os.path.join(cache_dir(), f"{namespace}.json")
        self._store: dict = {}
        self._dirty = False
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    self._store = json.load(fh)
            except (ValueError, OSError):
                self._store = {}

    @staticmethod
    def _key(text: str, input_type: str) -> str:
        digest = hashlib.sha256(f"{input_type}\x00{text}".encode("utf-8"))
        return digest.hexdigest()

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
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(self._store, fh)
        self._dirty = False


class EmbeddingProvider(ABC):
    """Common interface. Subclasses implement ``_embed_raw`` only."""

    name: str = "base"
    model: str = ""

    def __init__(self, use_cache: bool = True) -> None:
        self.cache: Optional[EmbeddingCache] = None
        self._use_cache = use_cache
        self.dim: Optional[int] = None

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
            return np.empty((0, 0), dtype=np.float64)

        results: List[Optional[np.ndarray]] = [None] * len(texts)
        missing_texts: List[str] = []
        missing_idx: List[int] = []

        if self.cache is not None:
            for i, text in enumerate(texts):
                cached = self.cache.get(text, input_type)
                if cached is None:
                    missing_texts.append(text)
                    missing_idx.append(i)
                else:
                    results[i] = cached
        else:
            missing_texts = list(texts)
            missing_idx = list(range(len(texts)))

        if missing_texts:
            fresh = np.asarray(self._embed_raw(missing_texts, input_type), dtype=np.float64)
            for j, idx in enumerate(missing_idx):
                vector = fresh[j]
                results[idx] = vector
                if self.cache is not None:
                    self.cache.put(missing_texts[j], input_type, vector)
            if self.cache is not None:
                self.cache.flush()

        matrix = np.vstack([np.asarray(r, dtype=np.float64) for r in results])
        self.dim = matrix.shape[1]
        return matrix

    @abstractmethod
    def _embed_raw(self, texts: List[str], input_type: str) -> np.ndarray:
        """Embed a list of texts with no caching. Returns (len(texts), dim).

        Concrete providers override this; ``@abstractmethod`` enforces that.
        """


class NIMProvider(EmbeddingProvider):
    """NVIDIA NIM embeddings (OpenAI-compatible endpoint)."""

    name = "nim"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        use_cache: bool = True,
        batch_size: int = 50,
    ) -> None:
        super().__init__(use_cache=use_cache)
        self.model = model or os.getenv("NIM_EMBED_MODEL", "nvidia/nv-embedqa-e5-v5")
        self.batch_size = batch_size
        api_key = api_key or os.getenv("NVIDIA_API_KEY")
        if not api_key:
            raise MissingAPIKey(NIM_SIGNUP_MESSAGE)
        from openai import OpenAI

        self.client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=api_key)
        self._init_cache()

    def _embed_raw(self, texts: List[str], input_type: str) -> np.ndarray:
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self.client.embeddings.create(
                input=batch,
                model=self.model,
                encoding_format="float",
                extra_body={"input_type": input_type, "truncate": "END"},
            )
            # The API preserves input order in response.data.
            ordered = sorted(response.data, key=lambda d: d.index)
            vectors.extend(item.embedding for item in ordered)
        return np.asarray(vectors, dtype=np.float64)


class OllamaProvider(EmbeddingProvider):
    """Local Ollama embeddings via its HTTP API."""

    name = "ollama"

    # nomic-embed-text is asymmetric and expects task prefixes.
    _PREFIX = {QUERY: "search_query: ", PASSAGE: "search_document: "}

    def __init__(
        self,
        model: Optional[str] = None,
        host: Optional[str] = None,
        use_cache: bool = True,
        timeout: float = 60.0,
    ) -> None:
        super().__init__(use_cache=use_cache)
        self.model = model or os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self._init_cache()

    def _add_prefix(self, texts: List[str], input_type: str) -> List[str]:
        prefix = self._PREFIX.get(input_type, "")
        if self.model.startswith("nomic-embed-text"):
            return [prefix + t for t in texts]
        return list(texts)

    def _embed_raw(self, texts: List[str], input_type: str) -> np.ndarray:
        import requests

        payload = {"model": self.model, "input": self._add_prefix(texts, input_type)}
        try:
            response = requests.post(
                f"{self.host}/api/embed", json=payload, timeout=self.timeout
            )
            response.raise_for_status()
        except requests.RequestException as exc:  # pragma: no cover - network path
            raise ProviderUnavailable(
                f"Could not reach Ollama at {self.host}. Is it running "
                f"(`ollama serve`) and is the model pulled (`ollama pull {self.model}`)?\n{exc}"
            ) from exc
        data = response.json()
        embeddings = data.get("embeddings")
        if not embeddings:
            raise ProviderUnavailable(
                f"Ollama returned no embeddings for model '{self.model}'. "
                f"Pull it first with `ollama pull {self.model}`."
            )
        return np.asarray(embeddings, dtype=np.float64)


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
                "`pip install sentence-transformers` or pick another provider."
            ) from exc
        self._model = SentenceTransformer(self.model)
        self._init_cache()

    def _embed_raw(self, texts: List[str], input_type: str) -> np.ndarray:
        # MiniLM-style models are symmetric, so input_type is ignored here.
        vectors = self._model.encode(list(texts), normalize_embeddings=False)
        return np.asarray(vectors, dtype=np.float64)


_FACTORY = {
    "nim": NIMProvider,
    "nvidia": NIMProvider,
    "ollama": OllamaProvider,
    "st": SentenceTransformerProvider,
    "sentence-transformers": SentenceTransformerProvider,
    "local": SentenceTransformerProvider,
}

PROVIDER_CHOICES = ["nim", "ollama", "st"]


def get_provider(name: str, use_cache: bool = True) -> EmbeddingProvider:
    """Instantiate a provider by name. Raises on unknown names."""
    key = name.lower().strip()
    if key not in _FACTORY:
        raise ValueError(
            f"Unknown provider '{name}'. Choose one of: {', '.join(PROVIDER_CHOICES)}."
        )
    return _FACTORY[key](use_cache=use_cache)

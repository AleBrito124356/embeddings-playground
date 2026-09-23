"""Thin helper for chat completions on NVIDIA NIM, plus a label cache.

Only used to auto-name clusters. Kept separate from the embedding providers so
that a missing NVIDIA_API_KEY degrades gracefully: clustering still runs and
tells you it fell back to keyword labels.

Every failure mode (no key, no ``openai`` package, rejected key, rate limit,
network) surfaces as an :class:`~embeddings_playground.errors.EmbeddingsPlaygroundError`
subclass with an actionable message, never as a raw SDK traceback.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from .embed import NIM_BASE_URL, cache_root, make_nim_client, map_openai_error, openai_error_types

DEFAULT_CHAT_MODEL = "meta/llama-3.3-70b-instruct"

__all__ = [
    "NIM_BASE_URL",
    "DEFAULT_CHAT_MODEL",
    "LabelCache",
    "get_nim_client",
    "nim_available",
    "nim_chat",
]


def nim_available() -> bool:
    """True if an API key is configured (does not verify the key is valid)."""
    return bool(os.getenv("NVIDIA_API_KEY"))


def get_nim_client(api_key: Optional[str] = None):
    """Build an OpenAI-compatible client pointed at NIM, or raise MissingAPIKey."""
    return make_nim_client(api_key)


def chat_model() -> str:
    return os.getenv("NIM_MODEL", DEFAULT_CHAT_MODEL)


def nim_chat(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 64,
    client: Any = None,
) -> str:
    """Run a single chat completion and return the assistant text ('' if empty)."""
    client = client or get_nim_client()
    model = model or chat_model()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except openai_error_types() as exc:  # type: ignore[misc]
        raise map_openai_error(exc, "NVIDIA NIM chat", model) from exc
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    return (choices[0].message.content or "").strip()


class LabelCache:
    """JSON cache of LLM cluster labels: sha256(model + member texts) -> label.

    Re-running ``cluster`` on the same data with the same model reuses the
    names instead of paying for (and waiting on) one chat call per cluster.
    """

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or os.path.join(cache_root(), "labels.json")
        self._store: Dict[str, str] = {}
        self._dirty = False
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    self._store = {str(k): str(v) for k, v in loaded.items()}
            except (ValueError, OSError):
                self._store = {}

    @staticmethod
    def key(model: str, members: List[str]) -> str:
        payload = json.dumps([model, list(members)], ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, model: str, members: List[str]) -> Optional[str]:
        return self._store.get(self.key(model, members))

    def put(self, model: str, members: List[str], label: str) -> None:
        self._store[self.key(model, members)] = label
        self._dirty = True

    def flush(self) -> None:
        if not self._dirty:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self._store, fh, ensure_ascii=False, indent=0)
        os.replace(tmp, self.path)
        self._dirty = False

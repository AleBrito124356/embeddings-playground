"""Shared exception types and user-facing messages."""

from __future__ import annotations

NIM_SIGNUP_MESSAGE = (
    "NVIDIA_API_KEY is not set.\n"
    "This provider talks to NVIDIA NIM, which has a free tier.\n"
    "  1. Open https://build.nvidia.com and sign in.\n"
    "  2. Click 'Get API Key' -- it starts with 'nvapi-'.\n"
    "  3. Copy .env.example to .env and paste the key, or export NVIDIA_API_KEY.\n"
    "No key? Everything also runs offline: --provider hash (zero setup, a\n"
    "lexical/subword baseline), --provider ollama (local server) or --provider st\n"
    "(sentence-transformers). `embeddings-playground demo` runs the whole tour offline."
)


class EmbeddingsPlaygroundError(RuntimeError):
    """Base class for every error this package raises deliberately.

    The CLI catches this class and prints the message without a traceback.
    """


class MissingAPIKey(EmbeddingsPlaygroundError):
    """Raised when a cloud provider is selected but no API key is configured."""


class ProviderUnavailable(EmbeddingsPlaygroundError):
    """A provider cannot be used right now: optional package missing, server
    unreachable, key rejected, rate limited, model not found..."""


class DataError(EmbeddingsPlaygroundError, ValueError):
    """Input data is unusable: missing file or column, empty text, duplicate
    ids, eval queries pointing at documents that are not in the corpus..."""


class UsageError(EmbeddingsPlaygroundError, ValueError):
    """A parameter is out of range for the data it is applied to (e.g. more
    clusters than documents) or names something that does not exist."""

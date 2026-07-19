"""Shared exception types and user-facing messages."""

from __future__ import annotations

NIM_SIGNUP_MESSAGE = (
    "NVIDIA_API_KEY is not set.\n"
    "This provider talks to NVIDIA NIM, which has a free tier.\n"
    "  1. Open https://build.nvidia.com and sign in.\n"
    "  2. Click 'Get API Key' -- it starts with 'nvapi-'.\n"
    "  3. Copy .env.example to .env and paste the key, or export NVIDIA_API_KEY.\n"
    "Prefer to stay offline? Use a local provider instead: --provider ollama "
    "or --provider st."
)


class EmbeddingsPlaygroundError(RuntimeError):
    """Base class for every error this package raises deliberately."""


class MissingAPIKey(EmbeddingsPlaygroundError):
    """Raised when a cloud provider is selected but no API key is configured."""


class ProviderUnavailable(EmbeddingsPlaygroundError):
    """Raised when a provider cannot be used, e.g. an optional import is missing."""

"""Thin helper for chat completions on NVIDIA NIM.

Only used to auto-name clusters. Kept separate from the embedding providers so
that a missing NVIDIA_API_KEY degrades gracefully: clustering still runs, it
just falls back to a heuristic label.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

from .errors import NIM_SIGNUP_MESSAGE, MissingAPIKey

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_CHAT_MODEL = "meta/llama-3.3-70b-instruct"


def nim_available() -> bool:
    """True if an API key is configured (does not verify the key is valid)."""
    return bool(os.getenv("NVIDIA_API_KEY"))


def get_nim_client(api_key: Optional[str] = None):
    """Build an OpenAI-compatible client pointed at NIM, or raise MissingAPIKey."""
    api_key = api_key or os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise MissingAPIKey(NIM_SIGNUP_MESSAGE)
    from openai import OpenAI

    return OpenAI(base_url=NIM_BASE_URL, api_key=api_key)


def nim_chat(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 64,
) -> str:
    """Run a single chat completion and return the assistant text."""
    client = get_nim_client()
    model = model or os.getenv("NIM_MODEL", DEFAULT_CHAT_MODEL)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return (response.choices[0].message.content or "").strip()

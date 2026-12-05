"""Endpoint and credential selection for the bundled revision agent."""

from __future__ import annotations

import os
import re
from urllib.parse import urlsplit

DEFAULT_ENDPOINTS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "minimax": "https://api.minimax.io/anthropic",
}


def provider_connection(provider: str, base_url: str = "", api_key_env: str = "", api_key_header: str = ""):
    if provider not in DEFAULT_ENDPOINTS:
        raise ValueError("Choose code_agent.provider from openai, anthropic, or minimax")
    prefix = provider.upper()
    endpoint = (os.getenv("KNOWEVO_BASE_URL") or base_url or os.getenv(f"{prefix}_BASE_URL") or DEFAULT_ENDPOINTS[provider]).rstrip("/")
    url = urlsplit(endpoint)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Set a base URL with an HTTP(S) origin and an optional API path")

    key_name = os.getenv("KNOWEVO_API_KEY_ENV")
    if not key_name:
        if os.getenv("KNOWEVO_API_KEY"):
            key_name = "KNOWEVO_API_KEY"
        elif api_key_env:
            key_name = api_key_env
        elif provider == "anthropic" and os.getenv("ANTHROPIC_AUTH_TOKEN") and not os.getenv("ANTHROPIC_API_KEY"):
            key_name = "ANTHROPIC_AUTH_TOKEN"
        else:
            key_name = f"{prefix}_API_KEY"
    key = os.getenv(key_name)
    if not key:
        raise ValueError(f"Set {key_name} for the {provider} revision agent")

    default_header = "Authorization" if provider == "openai" or key_name == "ANTHROPIC_AUTH_TOKEN" else "x-api-key"
    header = os.getenv("KNOWEVO_API_KEY_HEADER") or api_key_header or default_header
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", header):
        raise ValueError("Set api_key_header to a valid HTTP header name")
    if provider != "openai" and header.lower() not in {"x-api-key", "authorization"}:
        raise ValueError("The Claude CLI supports x-api-key or Authorization")
    return endpoint, key, header

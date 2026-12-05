"""Selector-driven reward provider registry."""

from __future__ import annotations

import os
from typing import Any, Dict

from KnowEvo.backends.rosetta import ESMFoldClient, resolve_server_url_selector

from .provider import RewardProvider
from .providers import RosettaProvider, SaProtProvider
from .task_registry import normalize_reward_backend_name


def _parse_server_max_concurrency(raw_value: str | None) -> int:
    value = (raw_value or "").strip()
    if not value:
        return 1
    parsed = int(value)
    if parsed <= 0:
        raise ValueError("SERVER_MAX_CONCURRENCY must be a positive integer.")
    return parsed


def _parse_server_initial_weights(raw_value: str | None) -> list[float] | None:
    value = (raw_value or "").strip()
    if not value:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        return None
    parsed = [float(part) for part in parts]
    if any(item <= 0.0 for item in parsed):
        raise ValueError("SERVER_INITIAL_WEIGHTS must contain positive floats.")
    return parsed


def _parse_server_urls(server_url: str | None, server_urls: str | None) -> str | list[str]:
    return resolve_server_url_selector(server_url=server_url, server_urls=server_urls)


def _config_or_env(config: Dict[str, Any], config_key: str, env_key: str) -> Any:
    value = config.get(config_key)
    if value is not None and str(value).strip():
        return value
    return os.getenv(env_key)


def _has_config_value(config: Dict[str, Any], key: str) -> bool:
    value = config.get(key)
    return value is not None and str(value).strip() != ""


def _server_urls_config_list(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [url.strip() for url in str(value or "").split(",") if url.strip()]


def _build_rosetta_provider_config(config: Dict[str, Any]) -> Dict[str, Any]:
    from KnowEvo.pl.config import Config

    has_explicit_rosetta_urls = _has_config_value(config, "server_url") or _has_config_value(
        config, "server_urls"
    )
    if has_explicit_rosetta_urls:
        server_url = config.get("server_url")
        server_urls = config.get("server_urls")
    else:
        server_url = os.getenv("SERVER_URL")
        server_urls = os.getenv("SERVER_URLS")
    server_max_concurrency = _parse_server_max_concurrency(
        _config_or_env(config, "server_max_concurrency", "SERVER_MAX_CONCURRENCY")
    )
    initial_weights_raw = (
        config.get("server_initial_weights")
        if has_explicit_rosetta_urls
        else _config_or_env(config, "server_initial_weights", "SERVER_INITIAL_WEIGHTS")
    )
    initial_server_weights = _parse_server_initial_weights(initial_weights_raw)

    selector_urls = _parse_server_urls(server_url, server_urls)
    client = ESMFoldClient(
        server_url=selector_urls,
        device_ids=Config["esmfold"]["devices"],
        initial_server_weights=initial_server_weights,
    )

    provider_config = {
        "server_url": server_url,
        "server_urls": _server_urls_config_list(server_urls),
        "server_max_concurrency": server_max_concurrency,
        "initial_server_weights": list(initial_server_weights) if initial_server_weights else None,
        "devices": list(Config.get("esmfold", {}).get("devices", [])),
        "esmfold": dict(Config.get("esmfold", {}) or {}),
    }
    return {
        "client": client,
        "config_dict": provider_config,
    }


def _build_saprot_provider_config(config: Dict[str, Any]) -> Dict[str, Any]:
    from KnowEvo.backends.saprot.http_client import SaProtClient

    server_url = (config.get("saprot_server_url") or "").strip() or "http://localhost:8011"
    timeout = int(config.get("saprot_timeout") or 120)
    client = SaProtClient(server_url=server_url, timeout=timeout)
    return {
        "client": client,
        "config_dict": {"server_url": server_url, "timeout": timeout},
    }


def create_provider(
    reward_backend: str,
    *,
    config: Dict[str, Any] | None = None,
) -> RewardProvider:
    normalized = normalize_reward_backend_name(reward_backend)
    resolved_config = dict(config or {})

    if normalized == "rosetta":
        rosetta_config = _build_rosetta_provider_config(resolved_config)
        return RosettaProvider(
            client=rosetta_config["client"],
            version=str(resolved_config.get("version") or "1.0"),
            config_dict=rosetta_config["config_dict"],
        )

    if normalized == "saprot":
        saprot_config = _build_saprot_provider_config(resolved_config)
        return SaProtProvider(
            client=saprot_config["client"],
            version=str(resolved_config.get("version") or "1.0"),
            config_dict=saprot_config["config_dict"],
        )

    supported = ["rosetta", "saprot"]
    raise ValueError(
        f"Unsupported reward_backend selector: {reward_backend}. Supported selectors: {supported}"
    )

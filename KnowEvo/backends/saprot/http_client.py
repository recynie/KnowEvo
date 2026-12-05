"""Thin HTTP client for the SaProt solubility scoring server."""

from __future__ import annotations

import logging
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 120


class SaProtClient:
    """Synchronous HTTP client for the SaProt solubility server."""

    def __init__(self, server_url: str = "http://localhost:8011", timeout: int = _DEFAULT_TIMEOUT) -> None:
        self.server_url = server_url.rstrip("/")
        self._timeout = timeout
        logger.debug("SaProtClient initialized: server_url=%s timeout=%ds", self.server_url, self._timeout)

    def predict(self, sequence: str) -> dict[str, Any]:
        url = f"{self.server_url}/predict"
        seq_len = len(sequence)
        logger.debug("SaProt predict: seq_len=%d url=%s", seq_len, url)
        t0 = time.monotonic()
        try:
            response = requests.post(url, json={"sequence": sequence}, timeout=self._timeout)
            response.raise_for_status()
            result = response.json()
            elapsed = time.monotonic() - t0
            logger.debug(
                "SaProt predict OK: seq_len=%d soluble_prob=%.4f elapsed=%.2fs",
                seq_len,
                result.get("soluble_probability", float("nan")),
                elapsed,
            )
            return result
        except requests.RequestException as exc:
            elapsed = time.monotonic() - t0
            logger.error("SaProt predict FAILED: seq_len=%d elapsed=%.2fs error=%s", seq_len, elapsed, exc)
            raise RuntimeError(f"SaProt server request failed: {exc}") from exc

    def health(self) -> dict[str, Any]:
        url = f"{self.server_url}/health"
        logger.debug("SaProt health check: url=%s", url)
        try:
            response = requests.get(url, timeout=self._timeout)
            response.raise_for_status()
            result = response.json()
            logger.info("SaProt health OK: %s", result)
            return result
        except requests.RequestException as exc:
            logger.warning("SaProt health check failed: %s", exc)
            raise RuntimeError(f"SaProt health check failed: {exc}") from exc

"""Rosetta stability reward provider."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any, Dict

from KnowEvo.pl.reward.contracts import BackendCapability, TypedExtensionPayload
from KnowEvo.pl.reward.provider import RewardProvider
from KnowEvo.pl.reward.rosetta_input import (
    ROSETTA_MAX_SEQUENCE_LENGTH,
    ROSETTA_SUPPORTED_RESIDUES,
    normalize_rosetta_sequence,
)
from KnowEvo.backends.rosetta import ESMFoldClient

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_SECONDS = 500


class RosettaProvider(RewardProvider):
    """RewardProvider wrapper around the Rosetta scoring client."""

    def __init__(
        self,
        client: ESMFoldClient,
        version: str = "1.0",
        config_dict: Dict[str, Any] | None = None,
    ) -> None:
        self._client = client
        self._version = version
        self._config_dict = dict(config_dict or {})
        self._config_hash = self._compute_config_hash()

    def _compute_config_hash(self) -> str:
        payload = json.dumps(self._build_runtime_state(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _build_runtime_state(self) -> Dict[str, Any]:
        return {
            "config": dict(self._config_dict),
            "server_urls": list(getattr(self._client, "server_urls", []) or []),
            "request_timeout": getattr(self._client, "_request_timeout", None),
            "probe_timeout": getattr(self._client, "_probe_timeout", None),
            "probe_poll_interval": getattr(self._client, "_probe_poll_interval", None),
            "probe_initial_backoff": getattr(self._client, "_probe_initial_backoff", None),
            "probe_max_backoff": getattr(self._client, "_probe_max_backoff", None),
            "probe_sequence": getattr(self._client, "_probe_sequence", None),
            "server_max_inflight": getattr(self._client, "_server_max_inflight", None),
        }

    async def get_capability(self) -> BackendCapability:
        return BackendCapability(
            name="rosetta",
            version=self._version,
            accepted_alphabet=ROSETTA_SUPPORTED_RESIDUES,
            max_sequence_length=ROSETTA_MAX_SEQUENCE_LENGTH,
            supports_structure=True,
            score_direction="minimize",
        )

    async def assert_backend_available(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, self._client.assert_any_server_reachable)
        except Exception as exc:
            raise RuntimeError(f"Rosetta backend is unavailable: {exc}") from exc

    async def score_sequence(
        self,
        sequence: str,
        protein_data: Dict[str, Any],
        extension: TypedExtensionPayload | None = None,
    ) -> Dict[str, Any]:
        del protein_data
        del extension
        normalized = self._normalize_sequence(sequence)

        submit_structure = getattr(self._client, "submit_structure", None)
        if callable(submit_structure):
            future = submit_structure(normalized)
        else:
            future = self._client.submit_prompt(normalized, return_structure=True)

        try:
            profile = await asyncio.wait_for(
                asyncio.wrap_future(future),
                timeout=_DEFAULT_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as exc:
            logger.error("Rosetta scoring timed out for sequence length %d", len(normalized))
            raise RuntimeError(
                f"Rosetta scoring timed out after {_DEFAULT_TIMEOUT_SECONDS}s"
            ) from exc
        except Exception as exc:
            logger.error("Rosetta scoring failed", exc_info=True)
            raise RuntimeError(f"Rosetta scoring failed: {exc}") from exc

        if not isinstance(profile, dict):
            raise RuntimeError(f"Invalid Rosetta response type: {type(profile)!r}")
        if "stability_score" not in profile:
            raise RuntimeError("Rosetta response missing stability_score")

        return profile

    def validate_input(
        self,
        sequence: str,
        protein_data: Dict[str, Any],
    ) -> None:
        del protein_data
        self._normalize_sequence(sequence)

    def extract_score(self, raw_payload: Dict[str, Any]) -> float:
        if "stability_score" not in raw_payload:
            raise RuntimeError("Rosetta response missing stability_score")
        return float(raw_payload["stability_score"])

    def describe_backend_state(self) -> Dict[str, Any]:
        return {
            "backend_name": "rosetta",
            "backend_version": self._version,
            "config_hash": self._compute_config_hash(),
            "config": dict(self._config_dict),
            "runtime": self._build_runtime_state(),
        }

    @staticmethod
    def _normalize_sequence(sequence: str) -> str:
        return normalize_rosetta_sequence(
            sequence,
            label="sequence",
            max_sequence_length=ROSETTA_MAX_SEQUENCE_LENGTH,
        )

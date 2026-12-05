"""SaProt solubility reward provider."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict

from KnowEvo.pl.reward.contracts import BackendCapability, TypedExtensionPayload
from KnowEvo.pl.reward.provider import RewardProvider
from KnowEvo.backends.saprot.http_client import SaProtClient

logger = logging.getLogger(__name__)

_SAPROT_SUPPORTED_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
_SAPROT_MAX_SEQUENCE_LENGTH = 1024
_DEFAULT_TIMEOUT_SECONDS = 120


class SaProtProvider(RewardProvider):
    """RewardProvider backed by the SaProt solubility scoring server."""

    def __init__(
        self,
        client: SaProtClient,
        version: str = "1.0",
        config_dict: Dict[str, Any] | None = None,
    ) -> None:
        self._client = client
        self._version = version
        self._config_dict = dict(config_dict or {})
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="saprot")
        self._config_hash = self._compute_config_hash()

    def _compute_config_hash(self) -> str:
        payload = json.dumps(
            {"server_url": self._client.server_url, "config": self._config_dict},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    async def get_capability(self) -> BackendCapability:
        return BackendCapability(
            name="saprot",
            version=self._version,
            accepted_alphabet=_SAPROT_SUPPORTED_RESIDUES,
            max_sequence_length=_SAPROT_MAX_SEQUENCE_LENGTH,
            supports_structure=False,
            score_direction="maximize",
        )

    async def assert_backend_available(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._client.health),
                timeout=10.0,
            )
        except Exception as exc:
            raise RuntimeError(
                f"SaProt backend at {self._client.server_url} is unavailable: {exc}"
            ) from exc

    def validate_input(self, sequence: str, protein_data: Dict[str, Any]) -> None:
        del protein_data
        normalized = (sequence or "").strip().upper()
        if not normalized:
            raise ValueError("sequence is empty")
        if len(normalized) > _SAPROT_MAX_SEQUENCE_LENGTH:
            raise ValueError(
                f"sequence exceeds max length {_SAPROT_MAX_SEQUENCE_LENGTH} for SaProt scoring"
            )
        invalid = sorted({ch for ch in normalized if ch not in _SAPROT_SUPPORTED_RESIDUES})
        if invalid:
            raise ValueError(
                f"sequence contains unsupported residues: {','.join(invalid)}. "
                f"SaProt supports only {_SAPROT_SUPPORTED_RESIDUES}."
            )

    async def score_sequence(
        self,
        sequence: str,
        protein_data: Dict[str, Any],
        extension: TypedExtensionPayload | None = None,
    ) -> Dict[str, Any]:
        del protein_data, extension
        normalized = (sequence or "").strip().upper()
        logger.debug("SaProtProvider.score_sequence: seq_len=%d", len(normalized))
        loop = asyncio.get_event_loop()
        try:
            result = await asyncio.wait_for(
                loop.run_in_executor(self._executor, self._client.predict, normalized),
                timeout=_DEFAULT_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as exc:
            logger.error("SaProtProvider.score_sequence timed out after %ds for seq_len=%d", _DEFAULT_TIMEOUT_SECONDS, len(normalized))
            raise RuntimeError(
                f"SaProt scoring timed out after {_DEFAULT_TIMEOUT_SECONDS}s"
            ) from exc
        except Exception as exc:
            logger.error("SaProtProvider.score_sequence failed: %s", exc)
            raise RuntimeError(f"SaProt scoring failed: {exc}") from exc

        if not isinstance(result, dict):
            raise RuntimeError(f"Invalid SaProt response type: {type(result)!r}")
        if "soluble_probability" not in result and "solubility_score" not in result:
            raise RuntimeError("SaProt response missing soluble_probability/solubility_score")
        logger.debug(
            "SaProtProvider.score_sequence result: soluble_prob=%.4f predicted_label=%s",
            result.get("soluble_probability", result.get("solubility_score", float("nan"))),
            result.get("predicted_label", result.get("label", "?")),
        )
        return result

    def extract_score(self, raw_payload: Dict[str, Any]) -> float:
        if "soluble_probability" in raw_payload:
            return float(raw_payload["soluble_probability"])
        if "solubility_score" in raw_payload:
            return float(raw_payload["solubility_score"])
        raise RuntimeError("SaProt response missing soluble_probability/solubility_score")

    def describe_backend_state(self) -> Dict[str, Any]:
        return {
            "backend_name": "saprot",
            "backend_version": self._version,
            "config_hash": self._config_hash,
            "server_url": self._client.server_url,
            "config": dict(self._config_dict),
        }

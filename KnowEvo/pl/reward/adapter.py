"""Adapter for converting backend payloads into canonical score comparisons."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from dataclasses import dataclass
import hashlib
import json
import logging
import math
from typing import Any

from .contracts import BackendCapability, RewardComparison
from .provider import RewardProvider

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeferredRewardRequest:
    """Lazy non-structure scoring request resolved by RewardAdapter on demand."""

    sequence: str
    protein_data: dict[str, Any]


def _coerce_payload_dict(raw_payload: dict[str, Any] | Any, *, label: str) -> dict[str, Any]:
    if not isinstance(raw_payload, dict):
        raise RuntimeError(f"{label} reward payload must resolve to a dict.")
    return raw_payload


def _safe_float(value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError("bool is not a valid score")
    return float(value)


class RewardAdapter:
    """Adapt existing futures or raw payloads into canonical score comparisons."""

    def __init__(self, provider: RewardProvider, *, future_timeout_s: float = 500) -> None:
        self._provider = provider
        self._future_timeout_s = float(future_timeout_s)

    async def _resolve_result(
        self,
        raw_result: Future | DeferredRewardRequest | dict[str, Any],
        *,
        label: str,
    ) -> dict[str, Any]:
        if isinstance(raw_result, DeferredRewardRequest):
            try:
                resolved = await asyncio.wait_for(
                    self._provider.score_sequence(raw_result.sequence, raw_result.protein_data),
                    timeout=self._future_timeout_s,
                )
            except asyncio.TimeoutError as exc:
                raise RuntimeError(
                    f"{label} reward future timed out after {self._future_timeout_s:.0f}s"
                ) from exc
            except Exception as exc:
                raise RuntimeError(f"{label} reward future failed: {exc}") from exc
            return _coerce_payload_dict(resolved, label=label)
        if isinstance(raw_result, Future):
            try:
                resolved = await asyncio.wait_for(
                    asyncio.wrap_future(raw_result),
                    timeout=self._future_timeout_s,
                )
            except asyncio.TimeoutError as exc:
                raise RuntimeError(
                    f"{label} reward future timed out after {self._future_timeout_s:.0f}s"
                ) from exc
            except Exception as exc:
                raise RuntimeError(f"{label} reward future failed: {exc}") from exc
            return _coerce_payload_dict(resolved, label=label)
        return _coerce_payload_dict(raw_result, label=label)

    async def _resolve_scored_result(
        self,
        raw_result: Future | DeferredRewardRequest | dict[str, Any],
        *,
        label: str,
    ) -> tuple[dict[str, Any], float]:
        payload = await self._resolve_result(raw_result, label=label)
        score = _safe_float(self._provider.extract_score(payload))
        return payload, score

    @staticmethod
    def _compute_config_hash(
        capability: BackendCapability,
        backend_state: dict[str, Any],
    ) -> str:
        config_hash = backend_state.get("config_hash")
        if isinstance(config_hash, str) and config_hash.strip():
            return config_hash

        provenance = {
            "backend_name": capability.name,
            "backend_version": capability.version,
            "backend_state": backend_state,
        }
        payload = json.dumps(provenance, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _compute_comparison(
        *,
        capability: BackendCapability,
        baseline_score: float,
        candidate_score: float,
    ) -> tuple[float, float]:
        raw_delta = candidate_score - baseline_score
        if capability.score_direction == "minimize":
            return raw_delta, baseline_score - candidate_score
        return raw_delta, raw_delta

    @staticmethod
    def _build_invalid_summary(
        *,
        backend_name: str,
        error: str,
        baseline_score: float,
        candidate_score: float,
    ) -> str:
        details: list[str] = [f"{backend_name} comparison failed: {error}."]
        if not math.isnan(baseline_score):
            details.append(f"Resolved baseline score: {baseline_score:.4f}.")
        if not math.isnan(candidate_score):
            details.append(f"Resolved candidate score: {candidate_score:.4f}.")
        return " ".join(details)

    @staticmethod
    def _build_comparison_summary(
        *,
        backend_name: str,
        baseline_score: float,
        candidate_score: float,
        raw_delta: float,
        normalized_score_gain: float,
    ) -> str:
        direction = "better" if normalized_score_gain > 0 else "worse" if normalized_score_gain < 0 else "unchanged"
        return (
            f"{backend_name} comparison resolved: baseline {baseline_score:.4f}, "
            f"candidate {candidate_score:.4f}, raw delta {raw_delta:.4f}, "
            f"normalized gain {normalized_score_gain:.4f}, candidate is {direction}."
        )

    async def evaluate_existing_results(
        self,
        baseline_result: Future | DeferredRewardRequest | dict[str, Any],
        candidate_result: Future | DeferredRewardRequest | dict[str, Any],
        *,
        baseline_sequence: str,
        candidate_sequence: str,
        protein_data: dict[str, Any],
    ) -> RewardComparison:
        """Evaluate already-submitted backend results without resubmitting work."""
        self._provider.validate_input(baseline_sequence, protein_data)
        self._provider.validate_input(candidate_sequence, protein_data)

        capability = await self._provider.get_capability()
        backend_state = self._provider.describe_backend_state()
        config_hash = self._compute_config_hash(capability, backend_state)
        logger.debug(
            "RewardAdapter.evaluate: backend=%s config_hash=%s baseline_len=%d candidate_len=%d",
            capability.name,
            config_hash,
            len(baseline_sequence),
            len(candidate_sequence),
        )

        baseline_payload: dict[str, Any] = {}
        candidate_payload: dict[str, Any] = {}
        baseline_score = math.nan
        candidate_score = math.nan
        baseline_task = asyncio.create_task(
            self._resolve_scored_result(baseline_result, label="baseline")
        )
        candidate_task = asyncio.create_task(
            self._resolve_scored_result(candidate_result, label="candidate")
        )

        done, pending = await asyncio.wait(
            {baseline_task, candidate_task},
            return_when=asyncio.FIRST_EXCEPTION,
        )
        if pending and not any(task.exception() for task in done):
            more_done, pending = await asyncio.wait(pending)
            done |= more_done
        if pending:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

        errors: list[str] = []

        if baseline_task.done() and not baseline_task.cancelled():
            baseline_exc = baseline_task.exception()
            if baseline_exc is None:
                baseline_payload, baseline_score = baseline_task.result()
                logger.debug("RewardAdapter baseline resolved: score=%.4f", baseline_score)
            else:
                logger.warning("RewardAdapter baseline resolution failed: %s", baseline_exc)
                errors.append(str(baseline_exc))

        if candidate_task.done() and not candidate_task.cancelled():
            candidate_exc = candidate_task.exception()
            if candidate_exc is None:
                candidate_payload, candidate_score = candidate_task.result()
                logger.debug("RewardAdapter candidate resolved: score=%.4f", candidate_score)
            else:
                logger.warning("RewardAdapter candidate resolution failed: %s", candidate_exc)
                errors.append(str(candidate_exc))

        if errors:
            error_text = "; ".join(errors)
            logger.warning("RewardAdapter comparison invalid: %s", error_text)
            return RewardComparison(
                baseline_score=baseline_score,
                candidate_score=candidate_score,
                raw_delta=math.nan,
                normalized_score_gain=math.nan,
                backend_name=capability.name,
                backend_version=capability.version,
                config_hash=config_hash,
                comparison_summary=self._build_invalid_summary(
                    backend_name=capability.name,
                    error=error_text,
                    baseline_score=baseline_score,
                    candidate_score=candidate_score,
                ),
                raw_baseline_payload=baseline_payload,
                raw_candidate_payload=candidate_payload,
                valid=False,
                error=error_text,
            )

        raw_delta, normalized_score_gain = self._compute_comparison(
            capability=capability,
            baseline_score=baseline_score,
            candidate_score=candidate_score,
        )
        logger.debug(
            "RewardAdapter result: backend=%s baseline=%.4f candidate=%.4f raw_delta=%.4f normalized_gain=%.4f",
            capability.name,
            baseline_score,
            candidate_score,
            raw_delta,
            normalized_score_gain,
        )
        return RewardComparison(
            baseline_score=baseline_score,
            candidate_score=candidate_score,
            raw_delta=raw_delta,
            normalized_score_gain=normalized_score_gain,
            backend_name=capability.name,
            backend_version=capability.version,
            config_hash=config_hash,
            comparison_summary=self._build_comparison_summary(
                backend_name=capability.name,
                baseline_score=baseline_score,
                candidate_score=candidate_score,
                raw_delta=raw_delta,
                normalized_score_gain=normalized_score_gain,
            ),
            raw_baseline_payload=baseline_payload,
            raw_candidate_payload=candidate_payload,
            valid=True,
            error=None,
        )

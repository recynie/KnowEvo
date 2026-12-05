"""Core reward and task-evaluation contract dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Optional


def _require_mapping(value: Dict[str, Any], field_name: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a dict")


def _require_non_empty_string(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


@dataclass
class BackendCapability:
    """Backend capability metadata for validation and comparison semantics."""

    name: str
    version: str
    accepted_alphabet: str
    max_sequence_length: int
    supports_structure: bool
    score_direction: str

    def __post_init__(self) -> None:
        _require_non_empty_string(self.name, "name")
        _require_non_empty_string(self.version, "version")
        _require_non_empty_string(self.accepted_alphabet, "accepted_alphabet")
        if not isinstance(self.max_sequence_length, int) or self.max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be a positive integer")
        if not isinstance(self.supports_structure, bool):
            raise ValueError("supports_structure must be a bool")
        if self.score_direction not in ("minimize", "maximize"):
            raise ValueError(
                f"score_direction must be 'minimize' or 'maximize', got: {self.score_direction}"
            )


@dataclass
class TypedExtensionPayload:
    """Typed extension channel for backend-specific knobs and metadata."""

    runtime: Dict[str, Any] = field(default_factory=dict)
    provider: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_mapping(self.runtime, "runtime")
        _require_mapping(self.provider, "provider")


@dataclass
class RewardInput:
    """Input contract for backend scoring."""

    sequence: str
    protein_data: Dict[str, Any]
    extension: TypedExtensionPayload | None = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.sequence, "sequence")
        if not isinstance(self.protein_data, dict):
            raise ValueError("protein_data must be a dict")
        if self.extension is not None and not isinstance(self.extension, TypedExtensionPayload):
            raise ValueError("extension must be TypedExtensionPayload when provided")


@dataclass
class RewardComparison:
    """Backend-agnostic comparison of baseline and candidate scores.

    `normalized_score_gain` is always positive when the candidate is better according to
    the backend's score direction, regardless of whether the backend minimizes or maximizes.
    """

    baseline_score: float
    candidate_score: float
    raw_delta: float
    normalized_score_gain: float
    backend_name: str
    backend_version: str
    config_hash: str
    comparison_summary: str
    raw_baseline_payload: Dict[str, Any]
    raw_candidate_payload: Dict[str, Any]
    valid: bool
    error: Optional[str] = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.backend_name, "backend_name")
        _require_non_empty_string(self.backend_version, "backend_version")
        if not isinstance(self.config_hash, str):
            raise ValueError("config_hash must be a string")
        if not isinstance(self.comparison_summary, str):
            raise ValueError("comparison_summary must be a string")
        _require_mapping(self.raw_baseline_payload, "raw_baseline_payload")
        _require_mapping(self.raw_candidate_payload, "raw_candidate_payload")
        if not isinstance(self.valid, bool):
            raise ValueError("valid must be a bool")
        if not self.valid and self.error is None:
            raise ValueError("invalid comparison must include error")
        if self.valid and self.error is not None:
            raise ValueError("valid comparison must not include error")
        if self.valid and not self.config_hash.strip():
            raise ValueError("valid comparison must include non-empty config_hash")

    @property
    def delta(self) -> float:
        """Alias for `raw_delta`."""
        return self.raw_delta

    @property
    def natural_language_summary(self) -> str:
        """Alias for `comparison_summary`."""
        return self.comparison_summary

    @property
    def is_improved(self) -> bool:
        """Whether the candidate improved over the baseline."""
        return bool(self.valid and self.normalized_score_gain > 0.0)


@dataclass(init=False)
class RewardResult(RewardComparison):
    """Backward-compatible wrapper around `RewardComparison`."""

    def __init__(
        self,
        baseline_score: float,
        candidate_score: float,
        delta: float | None = None,
        is_improved: bool | None = None,
        backend_name: str = "",
        backend_version: str = "",
        config_hash: str = "",
        natural_language_summary: str = "",
        raw_baseline_payload: Dict[str, Any] | None = None,
        raw_candidate_payload: Dict[str, Any] | None = None,
        valid: bool = True,
        error: Optional[str] = None,
        *,
        raw_delta: float | None = None,
        normalized_score_gain: float | None = None,
        comparison_summary: str | None = None,
    ) -> None:
        resolved_raw_delta = raw_delta if raw_delta is not None else (delta if delta is not None else 0.0)

        if normalized_score_gain is None:
            if is_improved is None:
                normalized_score_gain = resolved_raw_delta
            elif math.isnan(resolved_raw_delta):
                normalized_score_gain = resolved_raw_delta
            elif is_improved:
                normalized_score_gain = abs(resolved_raw_delta)
            else:
                normalized_score_gain = -abs(resolved_raw_delta) if resolved_raw_delta != 0 else 0.0

        super().__init__(
            baseline_score=baseline_score,
            candidate_score=candidate_score,
            raw_delta=resolved_raw_delta,
            normalized_score_gain=normalized_score_gain,
            backend_name=backend_name,
            backend_version=backend_version,
            config_hash=config_hash,
            comparison_summary=comparison_summary
            if comparison_summary is not None
            else natural_language_summary,
            raw_baseline_payload=dict(raw_baseline_payload or {}),
            raw_candidate_payload=dict(raw_candidate_payload or {}),
            valid=valid,
            error=error,
        )


@dataclass
class TaskFeedbackItem:
    """Task-specific user-facing feedback extracted from backend payloads."""

    key: str
    label: str
    baseline_value: Any = None
    candidate_value: Any = None
    delta: float | None = None
    summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty_string(self.key, "key")
        _require_non_empty_string(self.label, "label")
        if not isinstance(self.summary, str):
            raise ValueError("summary must be a string")
        _require_mapping(self.metadata, "metadata")


@dataclass
class TaskEvaluation:
    """Task-level interpretation of a backend comparison."""

    task_type: str
    success: bool
    summary: str
    comparison: RewardComparison
    feedback_items: list[TaskFeedbackItem]
    raw_baseline_payload: Dict[str, Any]
    raw_candidate_payload: Dict[str, Any]
    valid: bool
    error: Optional[str] = None

    def __post_init__(self) -> None:
        _require_non_empty_string(self.task_type, "task_type")
        if not isinstance(self.success, bool):
            raise ValueError("success must be a bool")
        if not isinstance(self.summary, str):
            raise ValueError("summary must be a string")
        if not isinstance(self.comparison, RewardComparison):
            raise ValueError("comparison must be a RewardComparison")
        if not isinstance(self.feedback_items, list):
            raise ValueError("feedback_items must be a list")
        if any(not isinstance(item, TaskFeedbackItem) for item in self.feedback_items):
            raise ValueError("feedback_items must contain only TaskFeedbackItem instances")
        _require_mapping(self.raw_baseline_payload, "raw_baseline_payload")
        _require_mapping(self.raw_candidate_payload, "raw_candidate_payload")
        if not isinstance(self.valid, bool):
            raise ValueError("valid must be a bool")
        if not self.valid and self.error is None:
            raise ValueError("invalid task evaluation must include error")
        if self.valid and self.error is not None:
            raise ValueError("valid task evaluation must not include error")

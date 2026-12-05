"""Concrete task adapters for the currently supported task types."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .contracts import BackendCapability, RewardComparison, TaskEvaluation, TaskFeedbackItem
from .task_adapter import TaskAdapter


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _delta_summary(*, label: str, baseline_value: Any, candidate_value: Any, delta: float | None, higher_is_better: bool) -> str:
    if delta is None or (isinstance(delta, float) and math.isnan(delta)):
        return f"{label} changed from {baseline_value} to {candidate_value}."
    direction = "increased" if delta > 0 else "decreased" if delta < 0 else "held steady"
    desirability = "better" if (delta > 0) == higher_is_better else "worse"
    if delta == 0:
        desirability = "neutral"
    return (
        f"{label} {direction} from {baseline_value} to {candidate_value} "
        f"(delta {delta:.4f}, {desirability} for this task)."
    )


@dataclass
class BaseTaskAdapter(TaskAdapter):
    task_type: str
    backend_name: str
    goal: str = ""
    score_label: str = ""
    feedback_keys: tuple[str, ...] = ()

    def validate_backend_capability(self, capability: BackendCapability) -> None:
        if capability.name != self.backend_name:
            raise ValueError(
                f"Task {self.task_type} is not compatible with backend {capability.name}. "
                f"Expected backend {self.backend_name}."
            )

    def evaluate(self, comparison: RewardComparison) -> TaskEvaluation:
        if comparison.backend_name != self.backend_name:
            raise ValueError(
                f"Task {self.task_type} is not compatible with comparison backend "
                f"{comparison.backend_name}. Expected backend {self.backend_name}."
            )
        if not comparison.valid:
            return TaskEvaluation(
                task_type=self.task_type,
                success=False,
                summary=f"{self.task_type} evaluation failed: {comparison.error}",
                comparison=comparison,
                feedback_items=[],
                raw_baseline_payload=comparison.raw_baseline_payload,
                raw_candidate_payload=comparison.raw_candidate_payload,
                valid=False,
                error=comparison.error,
            )

        success = comparison.normalized_score_gain > 0.0
        return TaskEvaluation(
            task_type=self.task_type,
            success=success,
            summary=self._build_summary(comparison, success=success),
            comparison=comparison,
            feedback_items=self._build_feedback_items(comparison),
            raw_baseline_payload=comparison.raw_baseline_payload,
            raw_candidate_payload=comparison.raw_candidate_payload,
            valid=True,
            error=None,
        )

    def _build_summary(self, comparison: RewardComparison, *, success: bool) -> str:
        status = "improved" if success else "did not improve"
        return (
            f"{self.task_type} {status}: baseline {comparison.baseline_score:.4f}, "
            f"candidate {comparison.candidate_score:.4f}, normalized gain "
            f"{comparison.normalized_score_gain:.4f}."
        )

    def _build_feedback_items(self, comparison: RewardComparison) -> list[TaskFeedbackItem]:
        raise NotImplementedError

    def build_objective(self, *, reward_backend: str, capability: BackendCapability) -> dict[str, Any]:
        task_definition = self._require_task_definition()
        available_inputs = task_definition.resolve_available_inputs(capability)
        return {
            "name": self.task_type,
            "task_type": self.task_type,
            "reward_backend": reward_backend,
            "goal": self.goal,
            "score_label": self.score_label,
            "score_direction": capability.score_direction,
            "success_semantics": "adapter_defined",
            "available_inputs": available_inputs,
            "feedback_keys": list(self.feedback_keys),
            "structure_input": {
                "allowed": self.allows_wild_type_structure(capability),
                "required": self.requires_wild_type_structure(capability),
            },
            "comparison_field": "normalized_score_gain",
            "improvement_if": "positive",
        }


class StabilityTaskAdapter(BaseTaskAdapter):
    def __init__(self) -> None:
        super().__init__(
            task_type="stability",
            backend_name="rosetta",
            goal="Improve structural stability by minimizing the stability score.",
            score_label="stability_score",
            feedback_keys=("stability_score", "energy_terms"),
        )

    def _build_feedback_items(self, comparison: RewardComparison) -> list[TaskFeedbackItem]:
        items = [
            TaskFeedbackItem(
                key="stability_score",
                label="Stability score",
                baseline_value=comparison.baseline_score,
                candidate_value=comparison.candidate_score,
                delta=comparison.raw_delta,
                summary=_delta_summary(
                    label="Stability score",
                    baseline_value=f"{comparison.baseline_score:.4f}",
                    candidate_value=f"{comparison.candidate_score:.4f}",
                    delta=comparison.raw_delta,
                    higher_is_better=False,
                ),
            )
        ]

        baseline_totals = comparison.raw_baseline_payload.get("totals") or {}
        candidate_totals = comparison.raw_candidate_payload.get("totals") or {}
        if isinstance(baseline_totals, dict) and isinstance(candidate_totals, dict):
            for term in sorted(set(baseline_totals) | set(candidate_totals)):
                baseline_value = _safe_float(baseline_totals.get(term))
                candidate_value = _safe_float(candidate_totals.get(term))
                if baseline_value is None or candidate_value is None:
                    continue
                delta = candidate_value - baseline_value
                items.append(
                    TaskFeedbackItem(
                        key=f"energy_term.{term}",
                        label=f"Energy term {term}",
                        baseline_value=baseline_value,
                        candidate_value=candidate_value,
                        delta=delta,
                        summary=_delta_summary(
                            label=f"Energy term {term}",
                            baseline_value=f"{baseline_value:.4f}",
                            candidate_value=f"{candidate_value:.4f}",
                            delta=delta,
                            higher_is_better=False,
                        ),
                        metadata={"source": "rosetta.totals", "term": term},
                    )
                )
        return items


class SolubilityTaskAdapter(BaseTaskAdapter):
    def __init__(self) -> None:
        super().__init__(
            task_type="solubility",
            backend_name="saprot",
            goal="Improve soluble probability by maximizing the solubility score.",
            score_label="solubility_score",
            feedback_keys=("soluble_probability", "predicted_label"),
        )

    def _build_feedback_items(self, comparison: RewardComparison) -> list[TaskFeedbackItem]:
        baseline_payload = comparison.raw_baseline_payload
        candidate_payload = comparison.raw_candidate_payload
        baseline_prob = _safe_float(
            baseline_payload.get("solubility_score", baseline_payload.get("soluble_probability"))
        )
        candidate_prob = _safe_float(
            candidate_payload.get("solubility_score", candidate_payload.get("soluble_probability"))
        )
        items = []
        if baseline_prob is not None and candidate_prob is not None:
            items.append(
                TaskFeedbackItem(
                    key="soluble_probability",
                    label="Soluble probability",
                    baseline_value=baseline_prob,
                    candidate_value=candidate_prob,
                    delta=candidate_prob - baseline_prob,
                    summary=_delta_summary(
                        label="Soluble probability",
                        baseline_value=f"{baseline_prob:.4f}",
                        candidate_value=f"{candidate_prob:.4f}",
                        delta=candidate_prob - baseline_prob,
                        higher_is_better=True,
                    ),
                )
            )

        candidate_label = candidate_payload.get("predicted_label", candidate_payload.get("label"))
        if candidate_label is not None:
            items.append(
                TaskFeedbackItem(
                    key="predicted_label",
                    label="Predicted label",
                    baseline_value=baseline_payload.get("predicted_label", baseline_payload.get("label")),
                    candidate_value=candidate_label,
                    delta=None,
                    summary=f"Candidate predicted label: {candidate_label}.",
                )
            )
        return items


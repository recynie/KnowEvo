from __future__ import annotations

import ast
import asyncio
import csv
import io
from copy import deepcopy
from difflib import SequenceMatcher
import gzip
import json
import logging
import random
import re
import statistics
import textwrap
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ..ace.ace import ContextBlock
from ..agent import (
    CodeAgentRevisionBackend,
    CodeAgentRevisionResult,
    CodeAgentRevisionRequest,
    PreparedCodeAgentRevision,
)
from ..agent.workspace_evidence import write_workspace_json
from ..tasks import get_default_block_sources
from .code_block_runtime import (
    SelectedBlockNode,
    build_context_program_source,
    inspect_strategy_block_source,
    screen_selected_block,
    summarize_trace_attribution,
    validate_block_trajectory_contract,
)
from .legacy_compat import warn_legacy_field_read
from .code_exec import ProgramCandidate, ProgramRegistry, resolve_allowed_mutation_types
from .multihop_flow import MultiHopFlow, SCORE_TERMS, SingleHopFlow
from .config import Config
from .trainer_task_runtime import (
    build_trainer_screening_objective,
    resolve_configured_trainer_task_binding,
    task_declares_structure_artifact,
)
from .nodes import (
    _build_wild_type_bundle_from_original_profile,
    _get_configured_reward_backend_default,
    _normalize_scoring_sequence,
    _resolve_active_task_runtime,
    manager as nodes_manager,
)
from .text_utils import extract_last_code_block, print_md

logger = logging.getLogger(__name__)
FORBIDDEN_BLOCK_INPUT_KEYS = frozenset(
    {
        "history",
        "hop_index",
        "stability_results",
        "energy_profile",
        "energy_feedback",
    }
)

@dataclass
class SampledContext:
    context_id: str
    program: ProgramCandidate | None
    selections: list[SelectedBlockNode]
    sampling_trace: list[dict[str, Any]] = field(default_factory=list)

    def runtime_payload(self) -> list[dict[str, Any]]:
        return [selection.runtime_dict() for selection in self.selections]


@dataclass
class ContextCaseResult:
    sample_id: str
    context_id: str
    action: str
    ddg: float | None
    mutations: list[dict[str, Any]]
    applied_mutations: list[dict[str, Any]]
    protein_data: dict[str, Any]
    seq: str
    selected_block_nodes: list[dict[str, Any]]
    activated_blocks: list[int]
    block_execution_trace: list[dict[str, Any]]
    block_collision_errors: list[dict[str, Any]]
    generator_error: str | None = None
    generator_notes: str = ""
    generator_stdout: str = ""
    generator_stderr: str = ""
    energy_deltas: dict[str, float] = field(default_factory=dict)
    stability_scores: dict[str, Any] = field(default_factory=dict)
    energy_profile_totals: dict[str, dict[str, float]] = field(default_factory=dict)
    raw_baseline_payload: dict[str, Any] = field(default_factory=dict)
    raw_candidate_payload: dict[str, Any] = field(default_factory=dict)
    modified_seq: str | None = None
    generator_input: dict[str, Any] = field(default_factory=dict)
    structure_artifact: dict[str, Any] = field(default_factory=dict)
    mutation_err_info: list[str] = field(default_factory=list)
    mutation_warning_info: list[str] = field(default_factory=list)
    score_delta: float | None = None
    sample_group_id: str | None = None
    task_evaluation: dict[str, Any] = field(default_factory=dict)
    task_feedback_items: list[dict[str, Any]] = field(default_factory=list)
    normalized_score_gain: float | None = None

    def __post_init__(self) -> None:
        self.task_evaluation = _normalize_task_mapping(self.task_evaluation)
        self.task_feedback_items = _normalize_task_feedback_items(self.task_feedback_items)
        if self.score_delta is None:
            self.score_delta = _extract_score_delta(
                self.task_evaluation,
                fallback=self.ddg,
            )
        if self.ddg is None:
            self.ddg = self.score_delta
        if self.normalized_score_gain is None:
            self.normalized_score_gain = _extract_normalized_score_gain(self.task_evaluation)

    @property
    def improved(self) -> bool:
        success = _extract_task_success(
            self.task_evaluation,
            action_label=self.action,
        )
        return bool(success)


@dataclass
class BlockCaseFeedback:
    sample_id: str
    context_id: str
    block_id: int
    block_nid: str
    mechanism: str
    condition_triggered: bool
    action_label: str
    proposed_mutations: list[dict[str, Any]]
    applied_mutations: list[dict[str, Any]]
    ddg: float | None
    energy_deltas: dict[str, float]
    stability_scores: dict[str, Any] = field(default_factory=dict)
    energy_profile_totals: dict[str, dict[str, float]] = field(default_factory=dict)
    raw_baseline_payload: dict[str, Any] = field(default_factory=dict)
    raw_candidate_payload: dict[str, Any] = field(default_factory=dict)
    generator_error: str | None = None
    collision_error: str | None = None
    feedback_text: str = ""
    execution_trace: dict[str, Any] = field(default_factory=dict)
    trajectory_digest: str = ""
    attribution_uncertain: bool = False
    protein_data: dict[str, Any] = field(default_factory=dict)
    seq: str = ""
    modified_seq: str | None = None
    generator_input: dict[str, Any] = field(default_factory=dict)
    structure_artifact: dict[str, Any] = field(default_factory=dict)
    mutation_err_info: list[str] = field(default_factory=list)
    mutation_warning_info: list[str] = field(default_factory=list)
    score_delta: float | None = None
    selected_block_nodes: list[dict[str, Any]] = field(default_factory=list)
    report_path: str = ""
    consumed_by_revision: bool = False
    source_phase: str = "forward"
    task_evaluation: dict[str, Any] = field(default_factory=dict)
    task_feedback_items: list[dict[str, Any]] = field(default_factory=list)
    normalized_score_gain: float | None = None
    forced_execution: bool = False
    condition_outcome: str = ""
    condition_accepted: bool | None = None
    condition_missed_success: bool = False

    def __post_init__(self) -> None:
        self.task_evaluation = _normalize_task_mapping(self.task_evaluation)
        self.task_feedback_items = _normalize_task_feedback_items(self.task_feedback_items)
        if self.score_delta is None:
            self.score_delta = _extract_score_delta(
                self.task_evaluation,
                fallback=self.ddg,
            )
        if self.ddg is None:
            self.ddg = self.score_delta
        if self.normalized_score_gain is None:
            self.normalized_score_gain = _extract_normalized_score_gain(self.task_evaluation)
        self.forced_execution = bool(self.forced_execution or self.execution_trace.get("forced_execution"))
        if self.condition_accepted is None:
            self.condition_accepted = bool(self.condition_triggered)
        if not self.condition_outcome:
            self.condition_outcome = _condition_outcome_from_values(
                condition_triggered=bool(self.condition_triggered),
                forced_execution=bool(self.forced_execution),
                action_label=self.action_label,
                evaluation_success=self.evaluation_success,
                generator_error=self.generator_error,
                execution_trace=self.execution_trace,
            )
        if not self.condition_missed_success:
            self.condition_missed_success = self.condition_outcome == "false_negative"

    @property
    def evaluation_success(self) -> bool:
        success = _extract_task_success(
            self.task_evaluation,
            action_label=self.action_label,
        )
        return bool(success)


@dataclass
class BlockFeedbackSummary:
    summary_id: str
    block_id: int
    block_nid: str
    epoch: int
    phase: str
    total_cases: int
    screened_cases: int
    accepted_cases: int
    rejected_cases: int
    success_cases: int
    no_mutation_cases: int
    collision_cases: int
    error_cases: int
    accepted_accuracy: float
    accept_rate: float
    mean_score_delta: float | None
    median_score_delta: float | None
    mean_normalized_score_gain: float | None
    avg_mutation_count: float
    mutation_type_counts: dict[str, int]
    common_errors: list[dict[str, Any]]
    representative_successes: list[dict[str, Any]]
    representative_failures: list[dict[str, Any]]
    outcome_counts: dict[str, int] = field(default_factory=dict)
    condition_true_positive: int = 0
    condition_false_positive: int = 0
    condition_false_negative: int = 0
    condition_true_negative: int = 0
    condition_precision: float = 0.0
    condition_recall: float = 0.0

    @property
    def improved_cases(self) -> int:
        return int(self.success_cases)

    @property
    def mean_ddg(self) -> float | None:
        return self.mean_score_delta

    @property
    def median_ddg(self) -> float | None:
        return self.median_score_delta

    def to_run_record(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["improved_cases"] = payload.get("success_cases", 0)
        payload["mean_ddg"] = payload.get("mean_score_delta")
        payload["median_ddg"] = payload.get("median_score_delta")
        for key in ("representative_successes", "representative_failures"):
            for item in list(payload.get(key) or []):
                if isinstance(item, dict):
                    if "score_delta" not in item:
                        item["score_delta"] = item.get("ddg")
                    if "ddg" not in item:
                        item["ddg"] = item.get("score_delta")
        return payload

    @property
    def pass_rate(self) -> float:
        return float(self.accepted_accuracy)

    @property
    def activated_cases(self) -> int:
        return int(self.accepted_cases)

    @property
    def stability_declined_cases(self) -> int:
        return self.not_improved_cases

    @property
    def not_improved_cases(self) -> int:
        return max(
            0,
            self.total_cases
            - self.rejected_cases
            - self.success_cases
            - self.no_mutation_cases
            - self.collision_cases
            - self.error_cases,
        )


@dataclass(frozen=True)
class RevisionJob:
    block_id: int
    block_nid: str
    epoch: int
    batch_index: int
    feedback_batch: list[dict[str, Any]]
    auxiliary_rejected_feedbacks: list[dict[str, Any]] = field(default_factory=list)
    feedback_cursor_start: int = 0
    feedback_cursor_end: int = 0
    rejected_feedback_cursor_start: int = 0
    rejected_feedback_cursor_end: int = 0

    @property
    def batch_label(self) -> str:
        return f"batch{self.batch_index + 1:03d}"

    @property
    def artifact_suffix(self) -> str | None:
        if self.batch_index == 0:
            return None
        return self.batch_label


@dataclass
class RevisionOutcome:
    job: RevisionJob
    candidate: SelectedBlockNode | None
    train_summary: BlockFeedbackSummary | None
    revision_backend: str = ""


_SUCCESS_ACTION_LABELS = frozenset(
    {
        "stability_improved",
        "task_improved",
        "evaluation_success",
    }
)

_NOT_IMPROVED_ACTION_LABELS = frozenset(
    {
        "stability_declined",
        "stability_not_improved",
        "task_not_improved",
        "evaluation_not_improved",
    }
)


def _normalize_task_payload(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return _normalize_task_payload(asdict(value))
    if isinstance(value, dict):
        return {
            str(key): _normalize_task_payload(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_task_payload(item) for item in value]
    if isinstance(value, set):
        return [_normalize_task_payload(item) for item in value]
    if hasattr(value, "__dict__"):
        return {
            str(key): _normalize_task_payload(item)
            for key, item in vars(value).items()
            if not callable(item)
        }
    return value


def _normalize_task_mapping(value: Any) -> dict[str, Any]:
    payload = _normalize_task_payload(value)
    return payload if isinstance(payload, dict) else {}


def _normalize_task_feedback_items(value: Any) -> list[dict[str, Any]]:
    payload = _normalize_task_payload(value)
    if payload is None:
        return []
    if not isinstance(payload, list):
        payload = [payload]
    items: list[dict[str, Any]] = []
    for item in payload:
        if isinstance(item, dict):
            items.append(item)
        else:
            items.append({"value": item})
    return items


def _extract_task_artifacts_mapping(value: Any) -> dict[str, Any]:
    payload = _normalize_task_payload(value)
    return payload if isinstance(payload, dict) else {}


def _extract_backend_extensions_mapping(value: Any) -> dict[str, Any]:
    payload = _normalize_task_payload(value)
    return payload if isinstance(payload, dict) else {}


def _extract_energy_profile_from_task_artifacts(
    task_artifacts: Any,
    *,
    fallback: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    payload = _extract_task_artifacts_mapping(task_artifacts)
    energy_profile = payload.get("energy_profile")
    if isinstance(energy_profile, dict):
        return deepcopy(energy_profile)
    return deepcopy(fallback) if isinstance(fallback, dict) else fallback


def _extract_task_success(
    task_evaluation: Any,
    *,
    action_label: str | None = None,
) -> bool | None:
    payload = _normalize_task_mapping(task_evaluation)
    for key in ("success", "is_improved", "improved"):
        value = payload.get(key)
        if isinstance(value, bool):
            return value
    comparison = payload.get("comparison")
    if isinstance(comparison, dict):
        for key in ("success", "is_improved", "improved"):
            value = comparison.get(key)
            if isinstance(value, bool):
                return value
    label = str(action_label or "").strip()
    if label in _SUCCESS_ACTION_LABELS:
        return True
    if label in _NOT_IMPROVED_ACTION_LABELS:
        return False
    return None


def _extract_score_delta(
    task_evaluation: Any,
    *,
    fallback: Any = None,
) -> float | None:
    payload = _normalize_task_mapping(task_evaluation)
    lookup = [payload]
    comparison = payload.get("comparison")
    if isinstance(comparison, dict):
        lookup.append(comparison)
    for container in lookup:
        for key in ("score_delta", "delta", "raw_delta", "ddg"):
            value = container.get(key)
            if isinstance(value, (int, float)):
                if key == "ddg":
                    warn_legacy_field_read(
                        context="code_block_trainer._extract_score_delta",
                        field_name="ddg",
                        replacement="score_delta",
                    )
                return float(value)
    if isinstance(fallback, (int, float)):
        return float(fallback)
    return None


def _extract_normalized_score_gain(task_evaluation: Any) -> float | None:
    payload = _normalize_task_mapping(task_evaluation)
    lookup = [payload]
    comparison = payload.get("comparison")
    if isinstance(comparison, dict):
        lookup.append(comparison)
    for container in lookup:
        for key in (
            "normalized_score_gain",
            "normalized_delta",
            "relative_improvement",
        ):
            value = container.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    return None


def _decision_outcome_from_action_label(action: str) -> str:
    label = str(action or "unknown")
    mapping = {
        "stability_improved": "improved",
        "task_improved": "improved",
        "evaluation_success": "improved",
        "stability_declined": "declined",
        "stability_not_improved": "declined",
        "task_not_improved": "declined",
        "evaluation_not_improved": "declined",
        "condition_rejected": "rejected_by_condition",
        "no_mutation": "no_mutation",
        "collision_dropped": "collision_dropped",
        "generator_error": "error",
    }
    return mapping.get(label, "other")


def _condition_outcome_from_values(
    *,
    condition_triggered: bool,
    forced_execution: bool,
    action_label: str,
    evaluation_success: bool,
    generator_error: str | None = None,
    execution_trace: dict[str, Any] | None = None,
) -> str:
    trace = execution_trace or {}
    error_stage = str(trace.get("error_stage") or "").strip().lower()
    if error_stage == "condition" or (
        str(action_label or "") == "condition_rejected" and generator_error
    ):
        return "condition_error"

    if condition_triggered:
        return "true_positive" if evaluation_success else "false_positive"

    if forced_execution:
        return "false_negative" if evaluation_success else "true_negative"

    if str(action_label or "") == "condition_rejected":
        return "condition_rejected"
    return "not_observed"


def _condition_counts_from_feedbacks(feedbacks: list[BlockCaseFeedback]) -> dict[str, int]:
    counts = {
        "true_positive": 0,
        "false_positive": 0,
        "false_negative": 0,
        "true_negative": 0,
    }
    for feedback in feedbacks:
        outcome = str(getattr(feedback, "condition_outcome", "") or "")
        if outcome in counts:
            counts[outcome] += 1
    return counts


def _condition_metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    tp = max(0, int(counts.get("true_positive", 0) or 0))
    fp = max(0, int(counts.get("false_positive", 0) or 0))
    fn = max(0, int(counts.get("false_negative", 0) or 0))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "condition_precision": round(precision, 6),
        "condition_recall": round(recall, 6),
    }


def _failure_priority(action_label: str) -> int:
    priority = {
        "generator_error": 0,
        "collision_dropped": 1,
        "no_mutation": 2,
        "stability_declined": 3,
        "stability_not_improved": 3,
        "task_not_improved": 3,
        "evaluation_not_improved": 3,
        "condition_rejected": 4,
    }
    return priority.get(str(action_label or ""), 5)


def _safe_mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _safe_median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _compact_revision_summary_payload(summary: BlockFeedbackSummary) -> dict[str, Any]:
    def _compact_representative(item: dict[str, Any]) -> dict[str, Any]:
        score_delta = item.get("score_delta")
        if score_delta is None:
            score_delta = item.get("ddg")
        return {
            "sample_id": item.get("sample_id"),
            "action_label": item.get("action_label"),
            "score_delta": score_delta,
            "normalized_score_gain": item.get("normalized_score_gain"),
            "evaluation_success": _extract_task_success(
                item.get("task_evaluation"),
                action_label=item.get("action_label"),
            ),
            "generator_error": item.get("generator_error"),
            "collision_error": item.get("collision_error"),
            "trajectory_digest": item.get("trajectory_digest"),
            "proposed_mutation_count": len(list(item.get("proposed_mutations") or [])),
            "applied_mutation_count": len(list(item.get("applied_mutations") or [])),
        }

    return {
        "summary_id": summary.summary_id,
        "block_id": summary.block_id,
        "block_nid": summary.block_nid,
        "epoch": summary.epoch,
        "phase": summary.phase,
        "total_cases": summary.total_cases,
        "screened_cases": summary.screened_cases,
        "accepted_cases": summary.accepted_cases,
        "rejected_cases": summary.rejected_cases,
        "success_cases": summary.success_cases,
        "improved_cases": summary.improved_cases,
        "accepted_accuracy": summary.accepted_accuracy,
        "accept_rate": summary.accept_rate,
        "mean_score_delta": summary.mean_score_delta,
        "median_score_delta": summary.median_score_delta,
        "mean_normalized_score_gain": summary.mean_normalized_score_gain,
        "avg_mutation_count": summary.avg_mutation_count,
        "failure_breakdown": {
            "not_improved_cases": summary.not_improved_cases,
            "stability_declined_cases": summary.stability_declined_cases,
            "no_mutation_cases": summary.no_mutation_cases,
            "collision_cases": summary.collision_cases,
            "error_cases": summary.error_cases,
        },
        "mutation_type_counts": dict(summary.mutation_type_counts),
        "outcome_counts": dict(summary.outcome_counts),
        "common_errors": list(summary.common_errors),
        "representative_successes": [
            _compact_representative(item) for item in list(summary.representative_successes or [])
        ],
        "representative_failures": [
            _compact_representative(item) for item in list(summary.representative_failures or [])
        ],
    }


def _feedback_condition_score(feedback: BlockCaseFeedback | dict[str, Any]) -> float | None:
    execution_trace = (
        feedback.execution_trace
        if isinstance(feedback, BlockCaseFeedback)
        else (feedback.get("execution_trace") or {})
    )
    value = execution_trace.get("condition_score")
    return float(value) if isinstance(value, (int, float)) else None


def _sample_id_from_protein_data(protein_data: dict[str, Any]) -> str:
    if not isinstance(protein_data, dict):
        return "unknown"
    return str(
        protein_data.get("id")
        or protein_data.get("name")
        or protein_data.get("ec_number")
        or "unknown"
    )


def _energy_deltas_from_profile(energy_profile: dict[str, Any] | None) -> dict[str, float]:
    if not energy_profile:
        return {}
    ori = energy_profile.get("ori_profile_totals") or {}
    mod = energy_profile.get("mod_profile_totals") or {}
    deltas: dict[str, float] = {}
    for key in sorted(set(ori) | set(mod)):
        ori_val = ori.get(key)
        mod_val = mod.get(key)
        if isinstance(ori_val, (int, float)) and isinstance(mod_val, (int, float)):
            deltas[key] = float(mod_val - ori_val)
    return deltas


def _numeric_payload(values: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(values, dict):
        return {}
    payload: dict[str, float] = {}
    for key, value in values.items():
        if isinstance(value, (int, float)):
            payload[str(key)] = float(value)
    return payload


def _stability_scores_payload(stability: dict[str, Any] | None) -> dict[str, float | None]:
    stability = stability or {}
    payload: dict[str, float | None] = {}
    for key in ("ori_stability_score", "mod_stability_score", "ddg"):
        value = stability.get(key)
        payload[key] = float(value) if isinstance(value, (int, float)) else None
    return payload


def _energy_profile_totals_payload(
    energy_profile: dict[str, Any] | None,
) -> dict[str, dict[str, float]]:
    energy_profile = energy_profile or {}
    return {
        "ori_profile_totals": _numeric_payload(energy_profile.get("ori_profile_totals")),
        "mod_profile_totals": _numeric_payload(energy_profile.get("mod_profile_totals")),
    }


def _energy_term_details(
    energy_profile_totals: dict[str, dict[str, float]] | None,
    *,
    energy_deltas: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    energy_profile_totals = energy_profile_totals or {}
    ori = _numeric_payload(energy_profile_totals.get("ori_profile_totals"))
    mod = _numeric_payload(energy_profile_totals.get("mod_profile_totals"))
    delta_lookup = _numeric_payload(energy_deltas)
    details: list[dict[str, Any]] = []
    for term in sorted(set(ori) | set(mod)):
        before = ori.get(term)
        after = mod.get(term)
        if before is None or after is None:
            continue
        details.append(
            {
                "term": term,
                "label": SCORE_TERMS.get(term, term),
                "before": float(before),
                "after": float(after),
                "delta": float(delta_lookup.get(term, after - before)),
            }
        )
    return details


def _format_optional_metric(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.3f}"
    return "n/a"


def _rosetta_summary_sentence(
    *,
    stability_scores: dict[str, Any] | None,
) -> str:
    stability_scores = stability_scores or {}
    before = stability_scores.get("ori_stability_score")
    after = stability_scores.get("mod_stability_score")
    ddg = stability_scores.get("ddg")
    if isinstance(before, (int, float)) and isinstance(after, (int, float)) and isinstance(ddg, (int, float)):
        return (
            "Post-hoc Rosetta validation changed the stability score from "
            f"{float(before):.3f} to {float(after):.3f} with score delta {float(ddg):+.3f}."
        )
    if isinstance(ddg, (int, float)):
        return f"Post-hoc Rosetta validation reported score delta {float(ddg):+.3f}."
    return "Detailed Rosetta stability scores were unavailable for this case."


def _rosetta_term_lines(
    *,
    energy_profile_totals: dict[str, dict[str, float]] | None,
    energy_deltas: dict[str, float] | None,
    limit: int | None = None,
) -> list[str]:
    details = sorted(
        _energy_term_details(
            energy_profile_totals,
            energy_deltas=energy_deltas,
        ),
        key=lambda item: abs(float(item["delta"])),
        reverse=True,
    )
    if limit is not None:
        details = details[: max(0, int(limit))]
    if not details:
        return ["- no detailed Rosetta reward-term breakdown available"]
    return [
        (
            f"- {item['label']} (`{item['term']}`): "
            f"before={item['before']:.3f}, after={item['after']:.3f}, delta={item['delta']:+.3f}"
        )
        for item in details
    ]


_LOCAL_TRAJECTORY_REPAIR_TRIGGER_TOKENS = (
    "weak action evidence",
    "missing action evidence",
    "weak condition evidence",
    "missing condition evidence",
    "weak structure evidence",
    "missing structure evidence",
    "insufficient structured trajectory payloads",
)


class _LocalTrajectoryPayloadRepairTransformer(ast.NodeTransformer):
    def __init__(self) -> None:
        super().__init__()
        self.applied_fixes: list[str] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node = self.generic_visit(node)
        arg_names = [arg.arg for arg in node.args.args]

        if node.name == "_record" and arg_names[:3] == ["self", "stage", "message"] and len(arg_names) >= 4:
            data_arg = arg_names[3]
            node.body = ast.parse(
                textwrap.dedent(
                    f"""
                    if hasattr(self, "record_trajectory"):
                        payload = dict({data_arg}) if isinstance({data_arg}, dict) else {{}}
                        if not payload:
                            payload = {{"reason": message, "event_stage": stage}}
                        self.record_trajectory(stage, message=message, data=payload)
                    """
                )
            ).body
            self.applied_fixes.append(
                "filled empty trajectory payloads in `_record()` with `reason` and `event_stage`"
            )
            return ast.fix_missing_locations(node)

        if node.name == "_emit_noop" and arg_names[:3] == ["self", "stage", "reason"] and node.args.kwarg:
            payload_arg = node.args.kwarg.arg
            node.body = ast.parse(
                textwrap.dedent(
                    f"""
                    payload_dict = dict({payload_arg}) if isinstance({payload_arg}, dict) else {{}}
                    if "reason" not in payload_dict:
                        payload_dict["reason"] = reason
                    if "event_stage" not in payload_dict:
                        payload_dict["event_stage"] = stage
                    if hasattr(self, "_record"):
                        self._record(stage, reason, payload_dict)
                    elif hasattr(self, "record_trajectory"):
                        self.record_trajectory(stage, message=reason, data=payload_dict)
                    """
                )
            ).body
            self.applied_fixes.append(
                "filled empty noop payloads in `_emit_noop()` with `reason` and `event_stage`"
            )
            return ast.fix_missing_locations(node)

        return node


def _should_attempt_local_trajectory_payload_repair(issues: list[str] | None) -> bool:
    issue_text = " ".join(str(item).strip().lower() for item in (issues or []) if str(item).strip())
    return any(token in issue_text for token in _LOCAL_TRAJECTORY_REPAIR_TRIGGER_TOKENS)


_PYTHON_SYNTAX_ERROR_TOKENS = (
    "syntaxerror",
    "indentationerror",
    "invalid syntax",
    "unexpected indent",
    "unindent does not match",
    "expected an indented block",
    "unterminated string literal",
    "eol while scanning",
    "eof while scanning",
)


def _has_python_syntax_issue(issues: list[str] | None) -> bool:
    """Return True if any issue string describes a Python SyntaxError or IndentationError."""
    issue_text = " ".join(str(item).strip().lower() for item in (issues or []) if str(item).strip())
    return any(token in issue_text for token in _PYTHON_SYNTAX_ERROR_TOKENS)


def _extract_syntax_error_detail(issues: list[str] | None) -> str:
    """Return a human-readable syntax-error description extracted from the issue list."""
    for item in issues or []:
        text = str(item).strip().lower()
        for token in _PYTHON_SYNTAX_ERROR_TOKENS:
            if token in text:
                return str(item).strip()
    return ""


def _local_truncation_syntax_repair(source: str) -> tuple[str | None, list[str]]:
    """Best-effort syntax repair for a truncated block file.

    Closes an unmatched trailing triple-quoted string, or trims up to 20
    broken trailing lines until ``ast.parse`` succeeds. Returns
    ``(repaired_source, applied_fixes)``, or ``(None, [])`` if no repair is
    needed or possible.
    """
    if not str(source or "").strip():
        return None, []

    try:
        ast.parse(source, mode="exec")
        return None, []
    except SyntaxError:
        pass

    lines = source.splitlines()
    applied_fixes: list[str] = []

    repaired_lines = list(lines)
    joined = "\n".join(repaired_lines)
    for triple_q in ('"""', "'''"):
        count = joined.count(triple_q)
        if count % 2 == 1:
            repaired_lines.append(triple_q)
            applied_fixes.append(f"closed unterminated {triple_q} string literal at end of file")
            break

    repaired_source = "\n".join(repaired_lines).rstrip() + "\n"
    try:
        ast.parse(repaired_source, mode="exec")
        return repaired_source, applied_fixes
    except SyntaxError:
        pass

    repaired_lines = list(lines)
    removed: list[str] = []
    for _ in range(min(20, len(repaired_lines))):
        if not repaired_lines:
            break
        removed.append(repaired_lines.pop())
        candidate = "\n".join(repaired_lines).rstrip()
        if not candidate:
            continue
        try:
            ast.parse(candidate + "\n", mode="exec")
            if removed:
                count_removed = len(removed)
                applied_fixes.append(
                    f"removed {count_removed} trailing broken line(s) that caused SyntaxError"
                )
            return candidate + "\n", applied_fixes
        except SyntaxError:
            continue

    return None, []


def _repair_revised_block_trajectory_payloads(
    source: str,
    *,
    issues: list[str] | None = None,
) -> tuple[str | None, list[str]]:
    if not str(source or "").strip():
        return None, []
    if not _should_attempt_local_trajectory_payload_repair(issues):
        return None, []

    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return None, []

    transformer = _LocalTrajectoryPayloadRepairTransformer()
    repaired_tree = transformer.visit(tree)
    ast.fix_missing_locations(repaired_tree)
    if not transformer.applied_fixes:
        return None, []

    repaired_source = ast.unparse(repaired_tree).strip() + "\n"
    if repaired_source.strip() == source.strip():
        return None, []
    return repaired_source, transformer.applied_fixes


def _normalize_revised_block_code(
    text: str,
    *,
    block_id: int,
    block_nid: str,
    expected_class_name: str,
) -> SelectedBlockNode:
    code = extract_last_code_block(text) or text
    code = re.sub(r"^\s*python\s*\n", "", code, count=1, flags=re.IGNORECASE).strip()
    if not code:
        raise ValueError("No Python code found in Code agent revision response")
    _assert_no_forbidden_block_inputs(code)
    inspected = inspect_strategy_block_source(
        code,
        block_id=block_id,
        block_nid=block_nid,
        source_label=f"<block-{block_id}-{block_nid}-candidate>",
    )
    if inspected.class_name != expected_class_name:
        raise ValueError(
            f"Revision agent must keep class name {expected_class_name}, got {inspected.class_name}"
        )
    trajectory_validation = validate_block_trajectory_contract(inspected)
    if not trajectory_validation.get("ok"):
        issues = trajectory_validation.get("issues") or ["unknown trajectory validation failure"]
        raise ValueError(
            "Revision agent block did not satisfy the runtime trajectory contract: "
            + "; ".join(str(item) for item in issues)
        )
    return inspected


def _post_revision_check_issues(payload: dict[str, Any]) -> list[str]:
    explicit_issues = _dedupe_nonempty_strings(list(payload.get("issues") or []))
    if explicit_issues:
        return explicit_issues

    issues: list[str] = []
    if payload.get("revised_block_present") is False:
        issues.append("output: output/revised_block.py is empty")
    if payload.get("analysis_present") is False:
        issues.append("output: output/revision_analysis.md is empty")
    if payload.get("response_present") is False and payload.get("revised_block_present") is False:
        issues.append("response: response.md is empty")
    self_check = payload.get("self_check")
    if isinstance(self_check, dict):
        for item in list(self_check.get("issues") or []):
            text = str(item).strip()
            if text:
                issues.append("self_check: " + text)
    normalize_error = str(payload.get("normalize_error") or "").strip()
    if normalize_error:
        issues.append("normalize: " + normalize_error)
    return _dedupe_nonempty_strings(issues)


def _build_post_revision_check_payload(
    *,
    repair_attempt: int,
    block_id: int,
    block_nid: str,
    expected_class_name: str,
    response_path: str,
    analysis_path: str,
    workspace_path: str,
    output_file: str,
    self_check: dict[str, Any] | None,
    normalize_error: str | None,
    candidate: SelectedBlockNode | None,
    revised_block_present: bool,
    analysis_present: bool,
    response_present: bool,
    revision_status: str | None = None,
    candidate_source_origin: str | None = None,
    extra_issues: list[str] | None = None,
) -> dict[str, Any]:
    derived_issues = list(extra_issues or [])
    if revision_status and revision_status != "completed" and (not revised_block_present or not analysis_present):
        derived_issues.append(f"backend: revision session ended with status {revision_status}")

    payload: dict[str, Any] = {
        "repair_attempt": repair_attempt,
        "attempt_label": Trainer._revision_attempt_label(repair_attempt),
        "block_id": block_id,
        "block_nid": block_nid,
        "expected_class_name": expected_class_name,
        "response_path": response_path,
        "analysis_path": analysis_path,
        "workspace_path": workspace_path,
        "output_file": output_file,
        "self_check": self_check or {"ok": False, "issues": ["self-check was not run"]},
        "normalize_ok": candidate is not None,
        "normalize_error": normalize_error,
        "candidate_source_origin": candidate_source_origin or "",
        "revision_status": str(revision_status or "").strip() or None,
        "revised_block_present": bool(revised_block_present),
        "analysis_present": bool(analysis_present),
        "response_present": bool(response_present),
        "candidate": (
            {
                "class_name": candidate.class_name,
                "mechanism": candidate.mechanism,
                "block_id": candidate.block_id,
                "block_nid": candidate.block_nid,
            }
            if candidate is not None
            else None
        ),
    }

    payload["issues"] = _post_revision_check_issues(
        {
            "self_check": payload["self_check"],
            "normalize_error": normalize_error,
            "revised_block_present": revised_block_present,
            "analysis_present": analysis_present,
            "response_present": response_present,
            "issues": derived_issues,
        }
    )
    payload["ok"] = bool(payload["self_check"].get("ok")) and candidate is not None and not payload["issues"]
    return payload


def _assert_no_forbidden_block_inputs(code: str) -> None:
    tree = ast.parse(code, mode="exec")
    visitor = _ForbiddenBlockInputVisitor()
    visitor.visit(tree)
    if not visitor.violations:
        return

    details = ", ".join(
        f"{key} (line {min(lines)})"
        for key, lines in sorted(visitor.violations.items())
    )
    raise ValueError(
        "Strategy block code may not access hidden runtime inputs: "
        f"{details}"
    )


def _literal_string(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Index):  # pragma: no cover - compatibility with older AST layouts
        return _literal_string(node.value)
    return None


class _ForbiddenBlockInputVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.violations: dict[str, list[int]] = defaultdict(list)

    def visit_Call(self, node: ast.Call) -> None:
        key = None
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
            key = _literal_string(node.args[0])
        if key in FORBIDDEN_BLOCK_INPUT_KEYS:
            self.violations[str(key)].append(getattr(node, "lineno", 0) or 0)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        key = _literal_string(node.slice)
        if key in FORBIDDEN_BLOCK_INPUT_KEYS:
            self.violations[str(key)].append(getattr(node, "lineno", 0) or 0)
        self.generic_visit(node)


def summarize_block_feedbacks(
    *,
    block_id: int,
    block_nid: str,
    epoch: int,
    phase: str,
    feedbacks: list[BlockCaseFeedback],
    total_cases_override: int | None = None,
) -> BlockFeedbackSummary:
    mutation_type_counts: dict[str, int] = {}
    score_deltas: list[float] = []
    normalized_score_gains: list[float] = []
    error_counts: dict[str, int] = {}
    outcome_counts: dict[str, int] = {}
    screened_cases = total_cases_override if total_cases_override is not None else len(feedbacks)
    rejected_labels = {"condition_rejected"}
    accepted_feedbacks: list[BlockCaseFeedback] = []
    success_feedbacks: list[BlockCaseFeedback] = []
    condition_counts = _condition_counts_from_feedbacks(feedbacks)
    condition_metrics = _condition_metrics_from_counts(condition_counts)

    for feedback in feedbacks:
        outcome = _decision_outcome_from_action_label(feedback.action_label)
        outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
        if feedback.action_label not in rejected_labels:
            accepted_feedbacks.append(feedback)
            if feedback.evaluation_success:
                success_feedbacks.append(feedback)
        if feedback.action_label not in rejected_labels and isinstance(feedback.score_delta, (int, float)):
            score_deltas.append(float(feedback.score_delta))
        if (
            feedback.action_label not in rejected_labels
            and isinstance(feedback.normalized_score_gain, (int, float))
        ):
            normalized_score_gains.append(float(feedback.normalized_score_gain))
        for mutation in feedback.applied_mutations or feedback.proposed_mutations:
            mutation_type = str(mutation.get("type") or "UNKNOWN")
            mutation_type_counts[mutation_type] = mutation_type_counts.get(mutation_type, 0) + 1
        if feedback.generator_error:
            error_counts[feedback.generator_error] = error_counts.get(feedback.generator_error, 0) + 1
        if feedback.collision_error:
            error_counts[feedback.collision_error] = error_counts.get(feedback.collision_error, 0) + 1

    def _success_sort_key(item: BlockCaseFeedback) -> tuple[float, float, float, str, str]:
        score_delta = float(item.score_delta) if isinstance(item.score_delta, (int, float)) else None
        normalized_gain = (
            float(item.normalized_score_gain)
            if isinstance(item.normalized_score_gain, (int, float))
            else None
        )
        sample_id = str(item.sample_id or "")
        context_id = str(item.context_id or "")
        if normalized_gain is not None:
            return (
                2.0,
                normalized_gain,
                abs(score_delta) if score_delta is not None else float("-inf"),
                sample_id,
                context_id,
            )
        if score_delta is not None:
            return (1.0, abs(score_delta), score_delta, sample_id, context_id)
        return (0.0, float("-inf"), float("-inf"), sample_id, context_id)

    def _failure_sort_key(item: BlockCaseFeedback) -> tuple[float, float, float, float, str, str]:
        action_priority = float(_failure_priority(item.action_label))
        has_numeric_signal = isinstance(item.normalized_score_gain, (int, float)) or isinstance(
            item.score_delta,
            (int, float),
        )
        normalized_gain = (
            float(item.normalized_score_gain)
            if isinstance(item.normalized_score_gain, (int, float))
            else float("-inf")
        )
        score_delta = float(item.score_delta) if isinstance(item.score_delta, (int, float)) else float("-inf")
        sample_id = str(item.sample_id or "")
        context_id = str(item.context_id or "")
        if not has_numeric_signal:
            return (0.0, action_priority, 0.0, 0.0, sample_id, context_id)
        if isinstance(item.normalized_score_gain, (int, float)):
            return (
                1.0,
                action_priority,
                normalized_gain,
                -abs(score_delta),
                sample_id,
                context_id,
            )
        return (2.0, action_priority, 0.0, -abs(score_delta), sample_id, context_id)

    successes = sorted(success_feedbacks, key=_success_sort_key, reverse=True)
    success_ids = {id(item) for item in successes}
    failures = [feedback for feedback in feedbacks if id(feedback) not in success_ids]
    failures = sorted(
        failures,
        key=_failure_sort_key,
    )

    def _represent(feedback: BlockCaseFeedback) -> dict[str, Any]:
        return {
            "sample_id": feedback.sample_id,
            "action_label": feedback.action_label,
            "score_delta": feedback.score_delta,
            "ddg": feedback.ddg,
            "normalized_score_gain": feedback.normalized_score_gain,
            "task_evaluation": feedback.task_evaluation,
            "task_feedback_items": feedback.task_feedback_items,
            "stability_scores": feedback.stability_scores,
            "energy_profile_totals": feedback.energy_profile_totals,
            "proposed_mutations": feedback.proposed_mutations,
            "applied_mutations": feedback.applied_mutations,
            "feedback_text": feedback.feedback_text,
            "generator_error": feedback.generator_error,
            "collision_error": feedback.collision_error,
            "trajectory_digest": feedback.trajectory_digest,
            "attribution_uncertain": feedback.attribution_uncertain,
            "execution_trace": feedback.execution_trace,
            "condition_triggered": feedback.condition_triggered,
            "condition_accepted": feedback.condition_accepted,
            "forced_execution": feedback.forced_execution,
            "condition_outcome": feedback.condition_outcome,
            "condition_missed_success": feedback.condition_missed_success,
        }

    avg_mutation_count = (
        round(sum(len(feedback.applied_mutations) for feedback in accepted_feedbacks) / len(accepted_feedbacks), 4)
        if accepted_feedbacks
        else 0.0
    )
    accepted_cases = len(accepted_feedbacks)
    rejected_cases = max(0, int(screened_cases) - int(accepted_cases))
    success_cases = len(successes)
    accepted_accuracy = round(success_cases / accepted_cases, 6) if accepted_cases else 0.0
    accept_rate = round(accepted_cases / screened_cases, 6) if screened_cases else 0.0

    return BlockFeedbackSummary(
        summary_id=f"block-{block_id}-nid-{block_nid}-e{epoch:03d}-{phase}",
        block_id=block_id,
        block_nid=block_nid,
        epoch=epoch,
        phase=phase,
        total_cases=screened_cases,
        screened_cases=screened_cases,
        accepted_cases=accepted_cases,
        rejected_cases=rejected_cases,
        success_cases=success_cases,
        no_mutation_cases=len([feedback for feedback in feedbacks if feedback.action_label == "no_mutation"]),
        collision_cases=len([feedback for feedback in feedbacks if feedback.action_label == "collision_dropped"]),
        error_cases=len([feedback for feedback in feedbacks if feedback.generator_error]),
        accepted_accuracy=accepted_accuracy,
        accept_rate=accept_rate,
        mean_score_delta=round(_safe_mean(score_deltas), 4) if score_deltas else None,
        median_score_delta=round(_safe_median(score_deltas), 4) if score_deltas else None,
        mean_normalized_score_gain=(
            round(_safe_mean(normalized_score_gains), 6) if normalized_score_gains else None
        ),
        avg_mutation_count=avg_mutation_count,
        mutation_type_counts=mutation_type_counts,
        common_errors=[
            {"error": error, "count": count}
            for error, count in sorted(error_counts.items(), key=lambda item: (-item[1], item[0]))[:5]
        ],
        representative_successes=[_represent(item) for item in successes[:3]],
        representative_failures=[_represent(item) for item in failures[:3]],
        outcome_counts=outcome_counts,
        condition_true_positive=condition_counts["true_positive"],
        condition_false_positive=condition_counts["false_positive"],
        condition_false_negative=condition_counts["false_negative"],
        condition_true_negative=condition_counts["true_negative"],
        condition_precision=condition_metrics["condition_precision"],
        condition_recall=condition_metrics["condition_recall"],
    )


def _preview_text(value: str, *, limit: int = 180) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _format_count_rate(numerator: int, denominator: int) -> str:
    num = max(0, int(numerator))
    den = max(0, int(denominator))
    rate = (num / den) if den else 0.0
    return f"{num}/{den} ({rate:.1%})"


def _format_optional_float(value: float | None, *, digits: int = 4) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _format_optional_rate(value: float | None) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{float(value):.1%}"


def _json_block(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


REPORT_PROTEIN_DATA_KEYS = (
    "ec_number",
    "name",
    "reaction",
    "kinetics",
    "metals_ions",
    "engineering",
    "general_information",
    "orig_stab",
)


def _has_report_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def _filtered_protein_data_for_report(protein_data: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(protein_data, dict):
        return {}
    filtered: dict[str, Any] = {}
    for key in REPORT_PROTEIN_DATA_KEYS:
        value = protein_data.get(key)
        if _has_report_value(value):
            filtered[key] = value
    return filtered


def _sanitize_wild_type_structure_for_report(structure: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(structure, dict):
        return None
    sanitized: dict[str, Any] = {}
    if "structure_available" in structure:
        sanitized["structure_available"] = bool(structure.get("structure_available"))
    else:
        sanitized["structure_available"] = bool(str(structure.get("pdb_path") or "").strip() or structure)
    for key in ("source", "sequence_hash", "stability_score", "note_path", "reason"):
        value = structure.get(key)
        if _has_report_value(value):
            sanitized[key] = value
    return sanitized or None


def _block_visible_input_for_report(feedback: BlockCaseFeedback) -> dict[str, Any]:
    generator_input = feedback.generator_input if isinstance(feedback.generator_input, dict) else {}
    sequence = generator_input.get("sequence")
    constraints = generator_input.get("constraints")
    objective = generator_input.get("objective")
    protein_data = generator_input.get("protein_data")
    wild_type_structure = generator_input.get("wild_type_structure")
    return {
        "sequence": sequence if isinstance(sequence, str) else str(feedback.seq or ""),
        "constraints": dict(constraints) if isinstance(constraints, dict) else {},
        "objective": dict(objective) if isinstance(objective, dict) else {},
        "wild_type_structure": _sanitize_wild_type_structure_for_report(wild_type_structure),
        "protein_data": _filtered_protein_data_for_report(
            protein_data if isinstance(protein_data, dict) else feedback.protein_data
        ),
    }


def _sequence_diff_summary(original_sequence: str, modified_sequence: str | None) -> dict[str, Any]:
    original = str(original_sequence or "")
    if modified_sequence is None:
        return {
            "modified_sequence_available": False,
            "changed": False,
            "length_delta": None,
            "edit_count": 0,
            "edits": [],
        }
    modified = str(modified_sequence or "")
    matcher = SequenceMatcher(a=original, b=modified)
    edits: list[dict[str, Any]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        edits.append(
            {
                "op": tag,
                "original_range": [i1 + 1, i2],
                "modified_range": [j1 + 1, j2],
                "original": original[i1:i2],
                "modified": modified[j1:j2],
            }
        )
    total_edits = len(edits)
    truncated = total_edits > 12
    if truncated:
        edits = edits[:12]
    return {
        "modified_sequence_available": True,
        "changed": original != modified,
        "length_delta": len(modified) - len(original),
        "edit_count": total_edits,
        "edits": edits,
        "truncated": truncated,
    }


def _sequence_block_lines(title: str, sequence: str | None) -> list[str]:
    return [
        f"### {title}",
        "```text",
        "null" if sequence is None else str(sequence),
        "```",
    ]


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def _read_text_if_exists(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8") if path.exists() else ""
    except Exception:
        return ""


def _dedupe_nonempty_strings(items: list[Any]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        deduped.append(text)
    return deduped


def _atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_bytes(content)
    tmp_path.replace(path)


def _safe_filename_token(value: Any, *, fallback: str = "item") -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "")).strip("-._")
    return token or fallback


def _node_identifier_sort_key(value: str) -> tuple[int, int | str]:
    text = str(value)
    if text.isdigit():
        return (0, int(text))
    return (1, text)


def _build_execution_trace_feedback(trace: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "condition_triggered": bool(trace.get("condition_triggered")),
        "condition_score": trace.get("condition_score"),
        "selected_for_execution": bool(trace.get("selected_for_execution")),
        "forced_execution": bool(trace.get("forced_execution")),
        "acceptance_reason": trace.get("acceptance_reason"),
        "input_overview": dict(trace.get("input_overview") or {}),
        "stage_timings_ms": dict(trace.get("stage_timings_ms") or {}),
        "error_stage": trace.get("error_stage"),
        "error_type": trace.get("error_type"),
        "error_message": trace.get("error_message"),
        "error_traceback": trace.get("error_traceback"),
        "proposed_mutations": list(trace.get("proposed_mutations") or []),
        "accepted_mutations": list(trace.get("accepted_mutations") or []),
        "collision_errors": list(trace.get("collision_errors") or []),
        "dropped_due_to_limit": list(trace.get("dropped_due_to_limit") or []),
        "proposed_mutation_count": len(trace.get("proposed_mutations") or []),
        "accepted_mutation_count": len(trace.get("accepted_mutations") or []),
        "collision_count": len(trace.get("collision_errors") or []),
        "dropped_due_to_limit_count": len(trace.get("dropped_due_to_limit") or []),
        "trajectory": list(trace.get("trajectory") or []),
        "trajectory_overflow": int(trace.get("trajectory_overflow", 0) or 0),
    }
    if trace.get("selection_reason") is not None:
        payload["selection_reason"] = trace.get("selection_reason")
    if trace.get("selection_rankings"):
        payload["selection_rankings"] = list(trace.get("selection_rankings") or [])
    if trace.get("condition_outcome") is not None:
        payload["condition_outcome"] = trace.get("condition_outcome")
    return payload


def _fallback_execution_trace(case: ContextCaseResult) -> dict[str, Any]:
    stderr_excerpt = _preview_text(case.generator_stderr, limit=600)
    stdout_excerpt = _preview_text(case.generator_stdout, limit=240)
    event_data: dict[str, Any] = {}
    if stderr_excerpt:
        event_data["generator_stderr_excerpt"] = stderr_excerpt
    if stdout_excerpt:
        event_data["generator_stdout_excerpt"] = stdout_excerpt
    return {
        "condition_score": None,
        "selected_for_execution": False,
        "acceptance_reason": "context_generator_error_before_block_trace",
        "input_overview": {},
        "stage_timings_ms": {},
        "error_stage": "context_program",
        "error_type": None,
        "error_message": case.generator_error,
        "error_traceback": stderr_excerpt or None,
        "proposed_mutations": [],
        "accepted_mutations": [],
        "collision_errors": list(case.block_collision_errors or []),
        "dropped_due_to_limit": [],
        "proposed_mutation_count": 0,
        "accepted_mutation_count": 0,
        "collision_count": len(case.block_collision_errors),
        "dropped_due_to_limit_count": 0,
        "trajectory": [
            {
                "index": 1,
                "stage": "context_program",
                "status": "error",
                "message": case.generator_error or "context program failed before block trace",
                "data": event_data,
            }
        ],
        "trajectory_overflow": 0,
    }


def _trajectory_digest(execution_trace: dict[str, Any]) -> str:
    trajectory = list(execution_trace.get("trajectory") or [])
    parts: list[str] = []
    for event in trajectory[:6]:
        stage = str(event.get("stage") or "?")
        status = str(event.get("status") or "?")
        part = f"{stage}:{status}"
        message = event.get("message")
        if message:
            part += f"({_preview_text(message, limit=60)})"
        parts.append(part)
    overflow = int(execution_trace.get("trajectory_overflow", 0) or 0)
    if len(trajectory) > 6 or overflow:
        parts.append("...")
    timings = execution_trace.get("stage_timings_ms") or {}
    if timings:
        timing_text = ", ".join(
            f"{key}={float(value):.1f}ms"
            for key, value in timings.items()
            if isinstance(value, (int, float))
        )
        if timing_text:
            parts.append(f"timings[{timing_text}]")
    error_stage = execution_trace.get("error_stage")
    error_type = execution_trace.get("error_type")
    if error_stage or error_type:
        parts.append("error=" + str(error_stage or "?") + ":" + str(error_type or "?"))
    return " -> ".join(parts) or "no_trajectory"


class Trainer:
    def __init__(
        self,
        *,
        revision_batch_size: int | None = None,
        run_dir: str | Path | None = None,
        epoch_sample_size: int | None = None,
        contexts_per_epoch: int | None = None,
        num_hop: int = 1,
        seed_block_sources: list[str] | None = None,
        feedback_bound: int | None = None,
        critique_min_cases: int | None = None,
        evaluation_batch_size: int | None = None,
        max_forward_cases: int | None = None,
        max_inflight_case_executions: int = 10,
        max_revision_workers: int = 8,
        max_pending_revision_jobs: int | None = None,
        node_sampling_backlog_threshold: int = 1,
        accept_threshold: float = 0.5,
        best_candidate_revision_interval: int | None = 10,
        evaluate_revision_checkpoint: Callable[[Path], Awaitable[None]] | None = None,
    ):
        if revision_batch_size is None:
            revision_batch_size = feedback_bound if feedback_bound is not None else 5
        effective_revision_batch_size = max(1, int(revision_batch_size))
        if critique_min_cases is not None:
            effective_revision_batch_size = max(
                effective_revision_batch_size,
                max(1, int(critique_min_cases)),
            )
        self.revision_batch_size = effective_revision_batch_size
        self.feedback_bound = self.revision_batch_size
        self.critique_min_cases = self.revision_batch_size
        self.block_feedback_threshold = self.revision_batch_size

        if epoch_sample_size is None:
            epoch_sample_size = evaluation_batch_size if evaluation_batch_size is not None else 50
        self.epoch_sample_size = max(1, int(epoch_sample_size))
        self.evaluation_batch_size = self.epoch_sample_size
        self.contexts_per_epoch = (
            max(1, int(contexts_per_epoch))
            if contexts_per_epoch is not None
            else None
        )
        self.max_forward_cases = max(1, int(max_forward_cases)) if max_forward_cases is not None else None
        self.max_inflight_case_executions = max(1, int(max_inflight_case_executions))
        self.max_revision_workers = max(1, int(max_revision_workers))
        self.max_pending_revision_jobs = (
            max(self.max_revision_workers, int(max_pending_revision_jobs))
            if max_pending_revision_jobs is not None
            else None
        )
        self.node_sampling_backlog_threshold = max(0, int(node_sampling_backlog_threshold))
        self.accept_threshold = max(0.0, min(1.0, float(accept_threshold)))
        self.auxiliary_rejected_score_window = 0.15
        self.max_auxiliary_rejected_per_revision = 1
        self.rejected_feedback_pool_capacity = max(4, 2 * self.revision_batch_size)
        self.max_revision_postcheck_repairs = 2
        self.num_hop = max(1, int(num_hop))
        self.revision_backend = CodeAgentRevisionBackend()
        self._revision_backend_info: dict[str, Any] | None = None
        self.registry = ProgramRegistry()
        self.epoch = 0
        self.total_forward_budget = 0
        self.screened_samples = 0
        self.screened_blocks = 0
        self.rejected_by_condition = 0
        self.structure_skipped_samples = 0
        self.forward_submitted = 0
        self.forward_completed = 0
        self.forward_failed = 0
        self.forward_improved = 0
        self.child_nodes_created = 0
        self.revision_jobs_submitted = 0
        self.revision_jobs_completed = 0
        self.revision_jobs_running = 0
        self._total_case_semaphore: asyncio.Semaphore | None = None
        self._revision_worker_semaphore: asyncio.Semaphore | None = None
        self._pending_forward_tasks: set[asyncio.Task] = set()
        self._pending_revision_tasks: set[asyncio.Task] = set()
        self._recent_sampled_contexts: deque[dict[str, Any]] = deque(maxlen=50)
        self._recent_completed_cases: deque[dict[str, Any]] = deque(maxlen=50)
        self._recent_revisions: deque[dict[str, Any]] = deque(maxlen=50)
        self._live_events: deque[dict[str, Any]] = deque(maxlen=50)
        self._last_sampling_blocked_state: dict[str, Any] | None = None
        self._shutdown_requested = False
        self._completion_timestamps: deque[float] = deque(maxlen=200)
        self._active_revision_jobs: dict[str, dict[str, Any]] = {}
        self._active_prefetched_structure_cache_refcounts: dict[str, int] = {}
        self._revision_batch_counters: dict[tuple[int, int, str], int] = {}
        self._last_saved_visualization_at = 0.0
        self._visualization_debounce_s = 1.0
        self._competitive_execution_deprecated_logged = False
        self.best_candidate_revision_interval = (
            max(0, int(best_candidate_revision_interval))
            if best_candidate_revision_interval is not None
            else 0
        )
        self._last_best_candidate_revision_checkpoint = 0
        self.evaluate_revision_checkpoint = evaluate_revision_checkpoint
        self._checkpoints_to_evaluate: deque[Path | Exception] = deque()

        if not run_dir:
            from datetime import datetime

            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            run_dir = f"runs/{timestamp}"
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.code_agent_cache_dir = self.run_dir / "code_agent_cache"
        self.code_agent_structure_cache_dir = self.code_agent_cache_dir / "structures"
        self.code_agent_structure_cache_dir.mkdir(parents=True, exist_ok=True)

        binding = self._resolve_configured_task_binding()
        block_sources = seed_block_sources or list(get_default_block_sources(binding.task_type))
        self.selection_method = Config.get("selection", {}).get("method", "posterior_lcb")
        self.block_trees: list[ContextBlock] = []
        for block_id, source in enumerate(block_sources):
            inspected = inspect_strategy_block_source(
                source,
                block_id=block_id,
                block_nid="0",
                source_label=f"<seed-block-{block_id}>",
            )
            trajectory_validation = validate_block_trajectory_contract(inspected)
            if not trajectory_validation.get("ok"):
                issues = trajectory_validation.get("issues") or ["unknown trajectory validation failure"]
                raise ValueError(
                    f"Seed block {block_id}:0 does not satisfy the runtime trajectory contract: "
                    + "; ".join(str(item) for item in issues)
                )
            self.block_trees.append(
                ContextBlock(inspected.source, root_tag=f"block{block_id}", selection_method=self.selection_method)
            )

        self._save_blocks()
        self._save_context_catalog(None)
        self._save_live_status()
        logger.info(
            "Initialized code block trainer with %s seed blocks, revision_batch_size=%s, epoch_sample_size=%s, contexts_per_epoch=%s, max_forward_cases=%s, max_inflight_case_executions=%s, max_revision_workers=%s, max_pending_revision_jobs=%s, node_sampling_backlog_threshold=%s, accept_threshold=%.2f, auxiliary_rejected_window=%.2f, auxiliary_rejected_per_revision=%s, rejected_feedback_pool_capacity=%s, run_dir=%s",
            len(self.block_trees),
            self.revision_batch_size,
            self.epoch_sample_size,
            self.contexts_per_epoch if self.contexts_per_epoch is not None else "auto",
            self.max_forward_cases if self.max_forward_cases is not None else "auto",
            self.max_inflight_case_executions,
            self.max_revision_workers,
            self.max_pending_revision_jobs if self.max_pending_revision_jobs is not None else "unbounded",
            self.node_sampling_backlog_threshold,
            self.accept_threshold,
            self.auxiliary_rejected_score_window,
            self.max_auxiliary_rejected_per_revision,
            self.rejected_feedback_pool_capacity,
            self.run_dir,
        )
        for block_id, block_tree in enumerate(self.block_trees):
            inspected = inspect_strategy_block_source(
                block_tree.content(block_tree.tree.root),
                block_id=block_id,
                block_nid=block_tree.tree.root,
                source_label=f"<seed-block-{block_id}-root>",
            )
            logger.info(
                "Seed block %s:%s class=%s mechanism=%s",
                block_id,
                block_tree.tree.root,
                inspected.class_name,
                _preview_text(inspected.mechanism, limit=160),
            )

    @staticmethod
    def _save_log(path: Path, content: str) -> None:
        _atomic_write_text(path, content)

    @staticmethod
    def _artifact_stem(base: str, *, suffix: str | None = None) -> str:
        if not suffix:
            return base
        return f"{base}.{suffix}"

    @staticmethod
    def _normalize_protein_data(protein_data: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(protein_data, dict):
            return {}
        normalized = dict(protein_data)
        reaction_raw = normalized.get("reaction", [{}])
        if isinstance(reaction_raw, str):
            try:
                normalized["reaction"] = eval(reaction_raw)
            except Exception:
                normalized["reaction"] = [{}]
        return normalized

    @staticmethod
    def _extract_int_positions(values: Any) -> list[int]:
        positions: list[int] = []
        if values is None:
            return positions
        if not isinstance(values, (list, tuple, set)):
            values = [values]
        for value in values:
            if value is None:
                continue
            for match in re.findall(r"\d+", str(value)):
                pos = int(match)
                if pos > 0 and pos not in positions:
                    positions.append(pos)
        return sorted(positions)

    @staticmethod
    def _resolve_configured_task_binding():
        return resolve_configured_trainer_task_binding()

    def _screening_input(
        self,
        protein_data: dict[str, Any],
        seq: str,
        *,
        wild_type_structure: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        normalized = self._normalize_protein_data(protein_data)
        protected_positions = {1}
        protected_positions.update(
            self._extract_int_positions(normalized.get("active_site_residues", []))
        )
        binding = self._resolve_configured_task_binding()
        return {
            "sequence": seq if isinstance(seq, str) else "",
            "protein_data": normalized,
            "constraints": {
                "sequence_length": len(seq or ""),
                "protected_positions": sorted(protected_positions),
                "max_mutations": 2,
                "allowed_mutation_types": resolve_allowed_mutation_types(binding.task_type),
            },
            "objective": build_trainer_screening_objective(binding),
            "wild_type_structure": deepcopy(wild_type_structure) if isinstance(wild_type_structure, dict) else None,
        }

    def _structure_cache_path(self, sequence_hash: str) -> Path:
        token = _safe_filename_token(sequence_hash, fallback="structure")
        return self.code_agent_structure_cache_dir / f"{token}.pdb.gz"

    def _no_structure_note_path(
        self,
        *,
        sample_id: str,
        sample_index: int,
        context_id: str,
    ) -> Path:
        sample_token = _safe_filename_token(sample_id, fallback="sample")
        context_token = _safe_filename_token(context_id, fallback="context")
        notes_dir = self.run_dir / "contexts" / "no_structure_notes"
        notes_dir.mkdir(parents=True, exist_ok=True)
        return notes_dir / f"sample{sample_index:05d}.{sample_token}.{context_token}.txt"

    def _write_no_structure_note(
        self,
        *,
        sample_id: str,
        sample_index: int,
        context_id: str,
        sequence: str,
        reward_backend: str,
    ) -> str:
        path = self._no_structure_note_path(
            sample_id=sample_id,
            sample_index=sample_index,
            context_id=context_id,
        )
        lines = [
            "No wild-type structure information is available for this sample.",
            "",
            f"sample_id: {sample_id}",
            f"sample_index: {sample_index}",
            f"context_id: {context_id}",
            f"reward_backend: {reward_backend}",
            f"sequence_length: {len(sequence or '')}",
            "",
            "This placeholder file exists so structure-aware strategies can detect the absence",
            "of a PDB/coordinate model and switch to sequence-only fallback behavior.",
        ]
        _atomic_write_text(path, "\n".join(lines) + "\n")
        return str(path)

    def _structure_cache_path_from_runtime_structure(
        self,
        runtime_structure: dict[str, Any] | None,
    ) -> str:
        if not isinstance(runtime_structure, dict):
            return ""
        sequence_hash = str(runtime_structure.get("sequence_hash") or "").strip()
        if not sequence_hash:
            return ""
        return str(self._structure_cache_path(sequence_hash))

    def _retain_prefetched_bundle_cache(self, bundle: dict[str, Any] | None) -> None:
        if not isinstance(bundle, dict):
            return
        cache_path = str(bundle.get("_staged_structure_cache_path") or "").strip()
        if not cache_path:
            cache_path = self._structure_cache_path_from_runtime_structure(bundle.get("runtime_structure"))
            if not cache_path:
                return
            bundle["_staged_structure_cache_path"] = cache_path
        self._active_prefetched_structure_cache_refcounts[cache_path] = (
            self._active_prefetched_structure_cache_refcounts.get(cache_path, 0) + 1
        )

    def _release_prefetched_bundle_cache(self, bundle: dict[str, Any] | None) -> None:
        if not isinstance(bundle, dict):
            return
        cache_path = str(bundle.get("_staged_structure_cache_path") or "").strip()
        if not cache_path:
            cache_path = self._structure_cache_path_from_runtime_structure(bundle.get("runtime_structure"))
        if not cache_path:
            return
        remaining = self._active_prefetched_structure_cache_refcounts.get(cache_path, 0)
        if remaining <= 1:
            self._active_prefetched_structure_cache_refcounts.pop(cache_path, None)
            return
        self._active_prefetched_structure_cache_refcounts[cache_path] = remaining - 1

    def _stage_structure_artifact(
        self,
        runtime_structure: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if not isinstance(runtime_structure, dict):
            return {}
        sequence_hash = str(runtime_structure.get("sequence_hash") or "").strip()
        source = str(runtime_structure.get("source") or "esmfold").strip() or "esmfold"
        pdb_path = str(runtime_structure.get("pdb_path") or "").strip()
        artifact: dict[str, Any] = {
            "available": False,
            "status": "missing_runtime_structure",
            "cache_format": "pdb.gz",
            "cache_path": "",
            "sequence_hash": sequence_hash,
            "source": source,
            "stability_score": runtime_structure.get("stability_score"),
        }
        if not sequence_hash or not pdb_path:
            return artifact

        cache_path = self._structure_cache_path(sequence_hash)
        artifact["cache_path"] = str(cache_path)
        artifact["status"] = "staged"
        source_path = Path(pdb_path)
        if cache_path.exists():
            artifact["available"] = True
            artifact["compressed_size_bytes"] = cache_path.stat().st_size
            return artifact
        if not source_path.exists():
            artifact["status"] = "missing_runtime_pdb"
            return artifact
        compressed = gzip.compress(source_path.read_bytes())
        _atomic_write_bytes(cache_path, compressed)
        artifact["available"] = True
        artifact["compressed_size_bytes"] = cache_path.stat().st_size
        return artifact

    @staticmethod
    def _structure_cache_paths_from_feedback_payload(
        feedback: BlockCaseFeedback | dict[str, Any],
    ) -> set[str]:
        payload = feedback if isinstance(feedback, dict) else asdict(feedback)
        structure_artifact = payload.get("structure_artifact") if isinstance(payload, dict) else {}
        if not isinstance(structure_artifact, dict):
            return set()
        cache_path = str(structure_artifact.get("cache_path") or "").strip()
        if not cache_path:
            return set()
        return {cache_path}

    def _live_structure_cache_paths(self) -> set[str]:
        live_paths: set[str] = set()
        for block_tree in self.block_trees:
            for node in block_tree.tree.all_nodes():
                data = getattr(node, "data", None)
                if data is None:
                    continue
                for feedback in list(getattr(data, "feedbacks", []) or []):
                    live_paths.update(self._structure_cache_paths_from_feedback_payload(feedback))
                for feedback in list(getattr(data, "rejected_feedbacks", []) or []):
                    live_paths.update(self._structure_cache_paths_from_feedback_payload(feedback))
        for job in self._active_revision_jobs.values():
            for path in list(job.get("structure_cache_paths") or []):
                text = str(path or "").strip()
                if text:
                    live_paths.add(text)
        for path, refcount in list(self._active_prefetched_structure_cache_refcounts.items()):
            if refcount > 0:
                live_paths.add(path)
        return live_paths

    def _cleanup_staged_structure_cache(self) -> None:
        live_paths = {Path(path).resolve() for path in self._live_structure_cache_paths()}
        if not self.code_agent_structure_cache_dir.exists():
            return
        for cache_path in self.code_agent_structure_cache_dir.glob("*.pdb.gz"):
            resolved = cache_path.resolve()
            if resolved in live_paths:
                continue
            try:
                cache_path.unlink()
            except FileNotFoundError:
                continue
            except Exception:
                logger.exception("Failed to remove stale staged structure cache: %s", cache_path)

    @staticmethod
    def _pending_rejected_feedback_count(node_data: Any) -> int:
        return Trainer._new_rejected_feedback_count(node_data)

    @staticmethod
    def _completed_feedback_cursor(node_data: Any) -> int:
        feedbacks = list(getattr(node_data, "feedbacks", []) or [])
        return max(0, min(int(getattr(node_data, "completed_feedback_cursor", 0) or 0), len(feedbacks)))

    @staticmethod
    def _completed_rejected_feedback_cursor(node_data: Any) -> int:
        rejected_feedbacks = list(getattr(node_data, "rejected_feedbacks", []) or [])
        return max(
            0,
            min(
                int(getattr(node_data, "completed_rejected_feedback_cursor", 0) or 0),
                len(rejected_feedbacks),
            ),
        )

    @classmethod
    def _new_feedback_records(cls, node_data: Any) -> list[dict[str, Any]]:
        feedbacks = list(getattr(node_data, "feedbacks", []) or [])
        return feedbacks[cls._completed_feedback_cursor(node_data) :]

    @classmethod
    def _new_rejected_feedback_records(cls, node_data: Any) -> list[dict[str, Any]]:
        rejected_feedbacks = list(getattr(node_data, "rejected_feedbacks", []) or [])
        return rejected_feedbacks[cls._completed_rejected_feedback_cursor(node_data) :]

    @classmethod
    def _new_feedback_count(cls, node_data: Any) -> int:
        return len(cls._new_feedback_records(node_data))

    @classmethod
    def _new_rejected_feedback_count(cls, node_data: Any) -> int:
        return len(cls._new_rejected_feedback_records(node_data))

    def _node_has_active_revision_job(
        self,
        *,
        block_id: int,
        block_nid: str,
        queued_or_running_jobs: dict[tuple[int, str], int] | None = None,
    ) -> bool:
        if queued_or_running_jobs is None:
            queued_or_running_jobs = self._queued_or_running_revision_jobs_by_node()
        return int(queued_or_running_jobs.get((int(block_id), str(block_nid)), 0) or 0) > 0

    def _is_auxiliary_rejected_feedback_candidate(self, feedback: BlockCaseFeedback | dict[str, Any]) -> bool:
        feedback_obj = feedback if isinstance(feedback, BlockCaseFeedback) else BlockCaseFeedback(**feedback)
        if feedback_obj.action_label != "condition_rejected":
            return False
        if feedback_obj.source_phase != "screen":
            return False
        if feedback_obj.generator_error:
            return False
        if bool(feedback_obj.attribution_uncertain):
            return False
        condition_score = _feedback_condition_score(feedback_obj)
        if condition_score is None:
            return False
        lower_bound = max(0.0, self.accept_threshold - self.auxiliary_rejected_score_window)
        return lower_bound <= condition_score < self.accept_threshold

    @staticmethod
    def _rank_auxiliary_rejected_feedbacks(
        feedbacks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        def _rank_key(item: tuple[int, dict[str, Any]]) -> tuple[float, int]:
            condition_score = _feedback_condition_score(item[1])
            return (condition_score if condition_score is not None else -1.0, item[0])

        ranked = sorted(
            enumerate(feedbacks),
            key=_rank_key,
            reverse=True,
        )
        return [item[1] for item in ranked]

    def _store_auxiliary_rejected_feedback(
        self,
        node_data: Any,
        record: dict[str, Any],
    ) -> list[dict[str, Any]]:
        pool = list(getattr(node_data, "rejected_feedbacks", []) or [])
        pool.append(record)
        ranked_pool = self._rank_auxiliary_rejected_feedbacks(pool)
        kept = ranked_pool[: self.rejected_feedback_pool_capacity]
        evicted = ranked_pool[self.rejected_feedback_pool_capacity :]
        node_data.rejected_feedbacks = kept
        return evicted

    async def _prefetch_wild_type_bundle(
        self,
        *,
        protein_data: dict[str, Any],
        seq: str,
        sample_index: int,
        sampled_context: SampledContext,
    ) -> dict[str, Any] | None:
        sample_id = _sample_id_from_protein_data(protein_data)
        binding = self._resolve_configured_task_binding()
        reward_backend = binding.reward_backend
        if not task_declares_structure_artifact(binding):
            try:
                _normalize_scoring_sequence(seq, label="Original", reward_backend=reward_backend)
            except ValueError as exc:
                self.structure_skipped_samples += 1
                self._emit_live_event(
                    "sample_skipped_unscorable",
                    sample_index=sample_index,
                    sample_id=sample_id,
                    context_id=sampled_context.context_id,
                    reward_backend=reward_backend,
                    error=str(exc),
                )
                logger.warning(
                    "Skipping sample %s for context %s because the `%s` backend cannot score it: %s",
                    sample_id,
                    sampled_context.context_id,
                    reward_backend,
                    exc,
                )
                return None
            note_path = self._write_no_structure_note(
                sample_id=sample_id,
                sample_index=sample_index,
                context_id=sampled_context.context_id,
                sequence=seq,
                reward_backend=reward_backend,
            )
            self._emit_live_event(
                "structure_prefetch_skipped",
                sample_index=sample_index,
                sample_id=sample_id,
                context_id=sampled_context.context_id,
                reward_backend=reward_backend,
                reason="task_without_structure_artifact",
            )
            return {
                "original_profile": None,
                "sanitized_original_profile": None,
                "runtime_structure": {
                    "structure_available": False,
                    "source": f"{reward_backend}_no_structure_fallback",
                    "note_path": note_path,
                    "reason": "no_structure_information_available",
                },
                "sanitized_structure": {
                    "structure_available": False,
                    "source": f"{reward_backend}_no_structure_fallback",
                    "note_path": note_path,
                    "reason": "no_structure_information_available",
                },
                "structure_path": "",
                "release_after_use": False,
                "reward_backend": reward_backend,
                "reward_backend_state": None,
            }
        try:
            resolved_runtime, reward_backend_state = await _resolve_active_task_runtime(
                task_type=binding.task_type,
                reward_backend=reward_backend,
            )
            reward_backend = resolved_runtime.reward_backend
            scoring_seq = _normalize_scoring_sequence(
                seq,
                label="Original",
                reward_backend=reward_backend,
                backend_capability=resolved_runtime.backend_capability,
            )
            future = nodes_manager.submit_structure(scoring_seq)
            original_profile = await asyncio.wait_for(asyncio.wrap_future(future), timeout=500)
            bundle = _build_wild_type_bundle_from_original_profile(
                original_profile,
                release_after_use=False,
                original_sequence=seq,
                reward_backend=reward_backend,
                backend_state=reward_backend_state,
            )
            self._retain_prefetched_bundle_cache(bundle)
            self._emit_live_event(
                "structure_prefetched",
                sample_index=sample_index,
                sample_id=sample_id,
                context_id=sampled_context.context_id,
                sequence_hash=bundle["runtime_structure"].get("sequence_hash"),
            )
            return bundle
        except Exception as exc:
            self.structure_skipped_samples += 1
            self._emit_live_event(
                "structure_prefetch_failed",
                sample_index=sample_index,
                sample_id=sample_id,
                context_id=sampled_context.context_id,
                error=str(exc),
            )
            logger.warning(
                "Skipping sample %s for context %s because wild-type structure prefetch failed: %s",
                sample_id,
                sampled_context.context_id,
                exc,
            )
            return None

    @staticmethod
    def _release_prefetched_wild_type_bundle(bundle: dict[str, Any] | None) -> None:
        if not isinstance(bundle, dict):
            return
        structure_path = str(bundle.get("structure_path") or "").strip()
        if not structure_path:
            return
        release_structure = getattr(nodes_manager, "release_structure", None)
        if not callable(release_structure):
            return
        try:
            release_structure(structure_path)
        except Exception:
            logger.exception("Failed to release prefetched wild-type structure: %s", structure_path)

    def _emit_live_event(self, event_type: str, **payload: Any) -> None:
        self._live_events.appendleft(
            {
                "ts": _utc_now_str(),
                "event_type": event_type,
                **payload,
            }
        )
        self._save_live_status()

    def _forward_rate_per_minute(self) -> float:
        now = time.time()
        timestamps = [ts for ts in self._completion_timestamps if now - ts <= 60.0]
        return round(float(len(timestamps)), 2)

    def _recent_failure_summary(self) -> list[dict[str, Any]]:
        counts: dict[str, int] = defaultdict(int)
        for event in self._live_events:
            event_type = str(event.get("event_type") or "")
            if event_type not in {"forward_failed", "revision_failed"}:
                continue
            reason = str(event.get("error") or event_type)
            counts[reason] += 1
        for item in self._recent_completed_cases:
            generator_error = item.get("generator_error")
            if generator_error:
                counts[str(generator_error)] += 1
        return [
            {"reason": reason, "count": count}
            for reason, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:10]
        ]

    def _queued_or_running_revision_jobs_by_node(self) -> dict[tuple[int, str], int]:
        counts: dict[tuple[int, str], int] = defaultdict(int)
        for job in self._active_revision_jobs.values():
            status = str(job.get("status") or "").strip().lower()
            if status not in {"queued", "running", "repairing"}:
                continue
            block_id = job.get("block_id")
            block_nid = job.get("block_nid")
            if block_id is None or block_nid is None:
                continue
            counts[(int(block_id), str(block_nid))] += 1
        return dict(counts)

    def _node_sampling_state(
        self,
        *,
        block_id: int,
        block_nid: str,
        queued_or_running_jobs: dict[tuple[int, str], int] | None = None,
    ) -> dict[str, Any]:
        if queued_or_running_jobs is None:
            queued_or_running_jobs = self._queued_or_running_revision_jobs_by_node()
        node_data = self.block_trees[block_id].data(block_nid)
        pending_feedback_count = self._new_feedback_count(node_data)
        queued_or_running_count = int(
            queued_or_running_jobs.get((int(block_id), str(block_nid)), 0) or 0
        )
        backlog_units = (pending_feedback_count // max(1, int(self.revision_batch_size))) + queued_or_running_count
        busy = queued_or_running_count > 0
        backlog_gated = backlog_units >= self.node_sampling_backlog_threshold
        reasons: list[str] = []
        if busy:
            reasons.append("busy_revision")
        if backlog_gated:
            reasons.append("backlog_threshold")
        return {
            "block_id": int(block_id),
            "block_nid": str(block_nid),
            "eligible": not reasons,
            "ineligible_reasons": reasons,
            "pending_feedback_count": pending_feedback_count,
            "queued_or_running_revision_jobs": queued_or_running_count,
            "backlog_units": backlog_units,
            "backlog_threshold": int(self.node_sampling_backlog_threshold),
        }

    def _sampling_eligibility_snapshot(self) -> dict[str, Any]:
        queued_or_running_jobs = self._queued_or_running_revision_jobs_by_node()
        blocks: list[dict[str, Any]] = []
        blocked_block_ids: list[int] = []
        for block_id, block_tree in enumerate(self.block_trees):
            node_states: list[dict[str, Any]] = []
            for node in block_tree.tree.all_nodes():
                node_states.append(
                    self._node_sampling_state(
                        block_id=block_id,
                        block_nid=node.identifier,
                        queued_or_running_jobs=queued_or_running_jobs,
                    )
                )
            node_states.sort(key=lambda item: _node_identifier_sort_key(str(item["block_nid"])))
            eligible_node_ids = [
                str(item["block_nid"])
                for item in node_states
                if bool(item.get("eligible"))
            ]
            if not eligible_node_ids:
                blocked_block_ids.append(block_id)
            blocks.append(
                {
                    "block_id": block_id,
                    "eligible_node_ids": eligible_node_ids,
                    "blocked_node_ids": [
                        str(item["block_nid"])
                        for item in node_states
                        if not bool(item.get("eligible"))
                    ],
                    "nodes": node_states,
                }
            )
        return {
            "node_sampling_backlog_threshold": int(self.node_sampling_backlog_threshold),
            "revision_batch_size": int(self.revision_batch_size),
            "blocked_block_ids": blocked_block_ids,
            "blocks": blocks,
        }

    def _has_schedulable_revision_work(self) -> bool:
        if self.max_pending_revision_jobs is not None:
            if len(self._active_revision_jobs) >= self.max_pending_revision_jobs:
                return False
        return bool(self._ready_block_nodes())

    @staticmethod
    def _sampling_blocked_payload(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
        blocked_ids = {
            int(item)
            for item in list(snapshot.get("blocked_block_ids") or [])
            if isinstance(item, int)
        }
        payload: list[dict[str, Any]] = []
        for block_entry in list(snapshot.get("blocks") or []):
            block_id = block_entry.get("block_id")
            if block_id not in blocked_ids:
                continue
            reasons: list[dict[str, Any]] = []
            for node_state in list(block_entry.get("nodes") or []):
                if bool(node_state.get("eligible")):
                    continue
                reasons.append(
                    {
                        "block_nid": node_state.get("block_nid"),
                        "ineligible_reasons": list(node_state.get("ineligible_reasons") or []),
                        "backlog_units": node_state.get("backlog_units"),
                        "queued_or_running_revision_jobs": node_state.get(
                            "queued_or_running_revision_jobs"
                        ),
                    }
                )
            payload.append(
                {
                    "block_id": block_id,
                    "blocked_nodes": reasons,
                }
            )
        payload.sort(key=lambda item: int(item.get("block_id") or 0))
        return payload

    @staticmethod
    def _sampling_deadlock_message(snapshot: dict[str, Any]) -> str:
        blocked_ids = list(snapshot.get("blocked_block_ids") or [])
        return (
            "Forward sampling deadlock: no eligible nodes remain for block trees "
            f"{blocked_ids}. No pending or schedulable revision work can unblock sampling."
        )

    def _pending_revision_nodes(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        queued_or_running_jobs = self._queued_or_running_revision_jobs_by_node()
        for block_id, block_tree in enumerate(self.block_trees):
            for node in block_tree.tree.all_nodes():
                node_data = getattr(node, "data", None)
                if node_data is None:
                    continue
                pending = self._new_feedback_count(node_data)
                pending_rejected = self._new_rejected_feedback_count(node_data)
                if pending <= 0 and pending_rejected <= 0:
                    continue
                node_depth = int(block_tree.tree.depth(node.identifier))
                ready_revisions = (
                    1
                    if (
                        pending >= self.block_feedback_threshold
                        and not self._node_has_active_revision_job(
                            block_id=block_id,
                            block_nid=node.identifier,
                            queued_or_running_jobs=queued_or_running_jobs,
                        )
                    )
                    else 0
                )
                items.append(
                    {
                        "block_id": block_id,
                        "block_nid": node.identifier,
                        "depth": node_depth,
                        "pending_feedback_count": pending,
                        "pending_rejected_feedback_count": pending_rejected,
                        "new_feedback_count": pending,
                        "new_rejected_feedback_count": pending_rejected,
                        "ready_batches": ready_revisions,
                    }
                )
        items.sort(
            key=lambda item: (
                -int(item["ready_batches"]),
                -int(item["depth"]),
                -int(item["pending_feedback_count"]),
                int(item["block_id"]),
                _node_identifier_sort_key(str(item["block_nid"])),
            )
        )
        return items

    def _revision_backlog_job_count(self) -> int:
        backlog = len(self._active_revision_jobs)
        queued_or_running_jobs = self._queued_or_running_revision_jobs_by_node()
        for block_id, block_tree in enumerate(self.block_trees):
            for node in block_tree.tree.all_nodes():
                node_data = getattr(node, "data", None)
                if node_data is None:
                    continue
                if self._node_has_active_revision_job(
                    block_id=block_id,
                    block_nid=node.identifier,
                    queued_or_running_jobs=queued_or_running_jobs,
                ):
                    continue
                pending = self._new_feedback_count(node_data)
                if pending < self.block_feedback_threshold:
                    continue
                backlog += 1
        return backlog

    def _revision_backlog_pause_payload(self) -> dict[str, int] | None:
        if self.max_pending_revision_jobs is None:
            return None
        max_pending_revision_jobs = int(self.max_pending_revision_jobs)
        backlog_estimate = int(self._revision_backlog_job_count())
        if backlog_estimate < max_pending_revision_jobs:
            return None
        return {
            "backlog_estimate": backlog_estimate,
            "max_pending_revision_jobs": max_pending_revision_jobs,
        }

    def _next_revision_batch_index(self, *, epoch: int, block_id: int, block_nid: str) -> int:
        key = (int(epoch), int(block_id), str(block_nid))
        batch_index = self._revision_batch_counters.get(key, 0)
        self._revision_batch_counters[key] = batch_index + 1
        return batch_index

    @staticmethod
    def _revision_history_count(node_data: Any) -> int:
        return len(list(getattr(node_data, "revision_history", []) or []))

    @staticmethod
    def _latest_revision_analysis_path(node_data: Any) -> str | None:
        history = list(getattr(node_data, "revision_history", []) or [])
        if not history:
            return None
        latest = history[-1] if isinstance(history[-1], dict) else {}
        path = str(latest.get("analysis_path") or "").strip()
        return path or None

    def _build_revision_lineage_payload(
        self,
        *,
        block_id: int,
        block_nid: str,
        class_name: str,
        mechanism: str,
    ) -> dict[str, Any]:
        entries = self.block_trees[block_id].revision_lineage_entries(
            target_nid=block_nid,
            block_id=block_id,
        )
        return {
            "target": {
                "block_id": block_id,
                "block_nid": block_nid,
                "class_name": class_name,
                "mechanism": mechanism,
            },
            "entry_count": len(entries),
            "entries": entries,
        }

    @staticmethod
    def _mutation_position_from_record(mutation: dict[str, Any]) -> int | None:
        parameters = mutation.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {}
        candidates = (
            parameters.get("pos"),
            parameters.get("position"),
            mutation.get("pos"),
            mutation.get("position"),
        )
        for raw in candidates:
            if raw is None or raw == "":
                continue
            try:
                return int(raw)
            except (TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _mutation_change_label(mutation: dict[str, Any]) -> str | None:
        parameters = mutation.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {}
        from_residue = str(parameters.get("from") or mutation.get("from") or "").strip()
        to_residue = str(parameters.get("to") or mutation.get("to") or "").strip()
        if not from_residue and not to_residue:
            return None
        return f"{from_residue or '?'}->{to_residue or '?'}"

    @classmethod
    def _historical_hotspot_payload(
        cls,
        *,
        historical_feedbacks: list[BlockCaseFeedback],
        historical_rejected_feedbacks: list[BlockCaseFeedback],
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        hotspot_counts: dict[int, dict[str, Any]] = {}

        def _remember(feedback: BlockCaseFeedback, *, outcome_key: str) -> None:
            mutations = list(feedback.applied_mutations or feedback.proposed_mutations or [])
            seen_positions: set[int] = set()
            for mutation in mutations:
                if not isinstance(mutation, dict):
                    continue
                position = cls._mutation_position_from_record(mutation)
                if position is None:
                    continue
                bucket = hotspot_counts.setdefault(
                    position,
                    {
                        "position": position,
                        "count": 0,
                        "accepted_case_count": 0,
                        "boundary_rejected_case_count": 0,
                        "mutation_types": defaultdict(int),
                        "residue_changes": defaultdict(int),
                    },
                )
                bucket["count"] += 1
                if position not in seen_positions:
                    bucket[outcome_key] += 1
                    seen_positions.add(position)
                mutation_type = str(mutation.get("type") or "UNKNOWN").strip() or "UNKNOWN"
                bucket["mutation_types"][mutation_type] += 1
                change_label = cls._mutation_change_label(mutation)
                if change_label:
                    bucket["residue_changes"][change_label] += 1

        for feedback in historical_feedbacks:
            _remember(feedback, outcome_key="accepted_case_count")
        for feedback in historical_rejected_feedbacks:
            _remember(feedback, outcome_key="boundary_rejected_case_count")

        payload: list[dict[str, Any]] = []
        for item in sorted(
            hotspot_counts.values(),
            key=lambda entry: (-int(entry["count"]), int(entry["position"])),
        )[: max(0, int(limit))]:
            mutation_types = {
                key: count
                for key, count in sorted(
                    dict(item["mutation_types"]).items(),
                    key=lambda kv: (-int(kv[1]), str(kv[0])),
                )
            }
            residue_changes = {
                key: count
                for key, count in sorted(
                    dict(item["residue_changes"]).items(),
                    key=lambda kv: (-int(kv[1]), str(kv[0])),
                )[:5]
            }
            payload.append(
                {
                    "position": int(item["position"]),
                    "count": int(item["count"]),
                    "accepted_case_count": int(item["accepted_case_count"]),
                    "boundary_rejected_case_count": int(item["boundary_rejected_case_count"]),
                    "mutation_types": mutation_types,
                    "residue_changes": residue_changes,
                }
            )
        return payload

    @classmethod
    def _historical_boundary_rejection_payload(
        cls,
        *,
        feedbacks: list[BlockCaseFeedback],
    ) -> dict[str, Any]:
        ranked = sorted(
            feedbacks,
            key=lambda item: (
                -(
                    _feedback_condition_score(item)
                    if _feedback_condition_score(item) is not None
                    else -1.0
                ),
                str(item.sample_id or ""),
            ),
        )
        scores = [
            float(score)
            for score in (_feedback_condition_score(item) for item in ranked)
            if isinstance(score, (int, float))
        ]
        return {
            "case_count": len(ranked),
            "top_sample_ids": [str(item.sample_id or "") for item in ranked[:5]],
            "condition_score_min": round(min(scores), 6) if scores else None,
            "condition_score_max": round(max(scores), 6) if scores else None,
            "representative_cases": [
                {
                    "sample_id": item.sample_id,
                    "condition_score": _feedback_condition_score(item),
                    "trajectory_digest": item.trajectory_digest,
                    "feedback_text": item.feedback_text,
                }
                for item in ranked[:3]
            ],
        }

    def _build_revision_history_summary_payload(
        self,
        *,
        block_id: int,
        block_nid: str,
        class_name: str,
        mechanism: str,
        epoch: int,
    ) -> dict[str, Any]:
        node_data = self.block_trees[block_id].data(block_nid)
        accepted_cursor = self._completed_feedback_cursor(node_data)
        rejected_cursor = self._completed_rejected_feedback_cursor(node_data)
        historical_feedbacks = [
            BlockCaseFeedback(**item)
            for item in list(getattr(node_data, "feedbacks", []) or [])[:accepted_cursor]
        ]
        historical_rejected_feedbacks = [
            BlockCaseFeedback(**item)
            for item in list(getattr(node_data, "rejected_feedbacks", []) or [])[:rejected_cursor]
        ]
        historical_summary = (
            _compact_revision_summary_payload(
                summarize_block_feedbacks(
                    block_id=block_id,
                    block_nid=block_nid,
                    epoch=epoch,
                    phase="historical",
                    feedbacks=historical_feedbacks,
                )
            )
            if historical_feedbacks
            else None
        )
        revision_history_entries = list(getattr(node_data, "revision_history", []) or [])
        return {
            "target": {
                "block_id": block_id,
                "block_nid": block_nid,
                "class_name": class_name,
                "mechanism": mechanism,
            },
            "history_cutoff": {
                "accepted_cursor": accepted_cursor,
                "boundary_rejected_cursor": rejected_cursor,
            },
            "prior_accepted": {
                "case_count": len(historical_feedbacks),
                "top_sample_ids": [str(item.sample_id or "") for item in historical_feedbacks[:5]],
                "summary": historical_summary,
            },
            "prior_boundary_rejections": self._historical_boundary_rejection_payload(
                feedbacks=historical_rejected_feedbacks,
            ),
            "persistent_hotspots": self._historical_hotspot_payload(
                historical_feedbacks=historical_feedbacks,
                historical_rejected_feedbacks=historical_rejected_feedbacks,
            ),
            "revision_history": {
                "successful_revision_count": len(revision_history_entries),
                "latest_analysis_path": self._latest_revision_analysis_path(node_data),
                "entries": [
                    {
                        "epoch": item.get("epoch"),
                        "batch_label": item.get("batch_label"),
                        "created_at": item.get("created_at"),
                        "child_nid": item.get("child_nid"),
                        "analysis_path": item.get("analysis_path"),
                    }
                    for item in revision_history_entries[-5:]
                    if isinstance(item, dict)
                ],
            },
        }

    def _save_revision_analysis_artifact(self, *, source_path: Path, artifact_stem: str) -> str:
        if not source_path.exists():
            return ""
        try:
            content = source_path.read_text(encoding="utf-8")
        except Exception:
            logger.exception("Failed to read revision analysis artifact: %s", source_path)
            return ""
        target_path = self.run_dir / "code_agent" / f"{artifact_stem}.analysis.md"
        self._save_log(target_path, content)
        return str(target_path)

    def _record_successful_revision_history(
        self,
        *,
        block_id: int,
        block_nid: str,
        epoch: int,
        batch_label: str,
        child_nid: str,
        analysis_path: str,
    ) -> None:
        node_data = self.block_trees[block_id].data(block_nid)
        node_data.revision_history.append(
            {
                "block_id": block_id,
                "block_nid": block_nid,
                "epoch": epoch,
                "batch_label": batch_label,
                "created_at": _utc_now_str(),
                "child_nid": child_nid,
                "analysis_path": str(analysis_path or "").strip(),
            }
        )

    def _serialize_case_for_live_status(self, case: ContextCaseResult) -> dict[str, Any]:
        selected = next(
            (
                trace
                for trace in case.block_execution_trace
                if trace.get("selected_for_execution")
            ),
            None,
        )
        return {
            "sample_id": case.sample_id,
            "context_id": case.context_id,
            "action": self._reported_case_action(case),
            "score_delta": case.score_delta,
            "normalized_score_gain": case.normalized_score_gain,
            "evaluation_success": case.improved,
            "task_evaluation": dict(case.task_evaluation or {}),
            "completed_at": _utc_now_str(),
            "selected_block_id": selected.get("block_id") if selected else None,
            "selected_block_nid": selected.get("block_nid") if selected else None,
            "generator_error": case.generator_error,
        }

    def _serialize_sampled_context(self, sampled_context: SampledContext) -> dict[str, Any]:
        return {
            "context_id": sampled_context.context_id,
            "selected_block_nodes": sampled_context.runtime_payload(),
            "sampling_trace": list(sampled_context.sampling_trace),
            "sampled_at": _utc_now_str(),
        }

    @staticmethod
    def _decision_outcome_from_action(
        action: str,
        *,
        task_evaluation: dict[str, Any] | None = None,
    ) -> str:
        success = _extract_task_success(task_evaluation, action_label=action)
        if success is True:
            return "improved"
        if success is False:
            return "declined"
        return _decision_outcome_from_action_label(action)

    @staticmethod
    def _reported_case_action(case: ContextCaseResult) -> str:
        label = str(case.action or "unknown")
        success = _extract_task_success(case.task_evaluation, action_label=label)
        if label in {"condition_rejected", "no_mutation", "collision_dropped", "generator_error"}:
            return label
        if success is True:
            return "task_improved"
        if success is False:
            return "task_not_improved"
        return label

    @staticmethod
    def _reward_backend_metadata() -> dict[str, Any]:
        return {
            "selector": "REWARD_BACKEND",
            "selected_backend": _get_configured_reward_backend_default(),
        }

    def _aggregate_reward_decision_outcomes(self) -> dict[str, int]:
        outcomes: dict[str, int] = defaultdict(int)
        for block_tree in self.block_trees:
            for node in block_tree.tree.all_nodes():
                node_data = getattr(node, "data", None)
                if node_data is None:
                    continue
                runs_history = dict(getattr(node_data, "runs_history", {}) or {})
                accepted_total = int(runs_history.get("total", 0) or 0)
                improved = int(runs_history.get("success", 0) or 0)
                no_mutation = int(runs_history.get("no_mutation_cases", 0) or 0)
                collision = int(runs_history.get("collision_cases", 0) or 0)
                error = int(runs_history.get("error_cases", 0) or 0)
                rejected = int(runs_history.get("condition_rejected", 0) or 0)
                declined = max(0, accepted_total - improved - no_mutation - collision - error)

                outcomes["improved"] += improved
                outcomes["declined"] += declined
                outcomes["rejected_by_condition"] += rejected
                outcomes["no_mutation"] += no_mutation
                outcomes["collision_dropped"] += collision
                outcomes["error"] += error
        return dict(outcomes)

    def _save_live_status(self) -> None:
        backlog_estimate = self._revision_backlog_job_count()
        reward_backend = self._reward_backend_metadata()
        sampling_snapshot = self._sampling_eligibility_snapshot()
        live_status = {
            "epoch": self.epoch,
            "reward_backend": reward_backend,
            "reward_decision_outcomes": self._aggregate_reward_decision_outcomes(),
            "sampling": {
                "node_sampling_backlog_threshold": self.node_sampling_backlog_threshold,
                "blocked_block_ids": list(sampling_snapshot.get("blocked_block_ids") or []),
                "blocked_blocks": self._sampling_blocked_payload(sampling_snapshot),
                "last_blocked_state": (
                    dict(self._last_sampling_blocked_state)
                    if isinstance(self._last_sampling_blocked_state, dict)
                    else None
                ),
            },
            "screening": {
                "samples": self.screened_samples,
                "blocks": self.screened_blocks,
                "rejected_by_condition": self.rejected_by_condition,
                "structure_skipped_samples": self.structure_skipped_samples,
            },
            "forward": {
                "submitted": self.forward_submitted,
                "completed": self.forward_completed,
                "failed": self.forward_failed,
                "improved": self.forward_improved,
                "accepted_cases_submitted": self.forward_submitted,
                "accepted_cases_completed": self.forward_completed,
                "accepted_accuracy": (
                    round(self.forward_improved / max(1, self.forward_completed - self.forward_failed), 4)
                    if (self.forward_completed - self.forward_failed) > 0
                    else 0.0
                ),
                "accept_rate": (
                    round(self.forward_submitted / self.screened_blocks, 4)
                    if self.screened_blocks
                    else 0.0
                ),
                "inflight": max(0, len(self._pending_forward_tasks)),
                "budget": self.total_forward_budget,
                "rate_per_minute": self._forward_rate_per_minute(),
            },
            "revision": {
                "submitted": self.revision_jobs_submitted,
                "completed": self.revision_jobs_completed,
                "running": self.revision_jobs_running,
                "queued_jobs": len(
                    [
                        item
                        for item in self._active_revision_jobs.values()
                        if str(item.get("status") or "") == "queued"
                    ]
                ),
                "backlog_estimate": backlog_estimate,
                "max_pending_jobs": self.max_pending_revision_jobs,
                "queued_nodes": self._pending_revision_nodes(),
                "active_jobs": list(self._active_revision_jobs.values()),
                "children_created": self.child_nodes_created,
            },
            "recent_failure_summary": self._recent_failure_summary(),
            "recent_sampled_contexts": list(self._recent_sampled_contexts),
            "recent_completed_cases": list(self._recent_completed_cases),
            "recent_revisions": list(self._recent_revisions),
            "events": list(self._live_events),
        }
        _atomic_write_text(
            self.run_dir / "live_status.json",
            json.dumps(live_status, ensure_ascii=False, indent=2),
        )

    def _schedule_visualization_save(self, *, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_saved_visualization_at) < self._visualization_debounce_s:
            return
        self._last_saved_visualization_at = now
        self._save_visualization_artifacts()

    def _node_metrics(self, block_id: int, block_nid: str) -> dict[str, Any]:
        node_data = self.block_trees[block_id].data(block_nid)
        runs_history = dict(node_data.runs_history)
        total = int(runs_history.get("total", 0) or 0)
        success = int(runs_history.get("success", 0) or 0)
        screened_total = int(runs_history.get("screened_total", 0) or 0)
        condition_rejected = int(runs_history.get("condition_rejected", 0) or 0)
        condition_counts = {
            "true_positive": int(runs_history.get("condition_true_positive", 0) or 0),
            "false_positive": int(runs_history.get("condition_false_positive", 0) or 0),
            "false_negative": int(runs_history.get("condition_false_negative", 0) or 0),
            "true_negative": int(runs_history.get("condition_true_negative", 0) or 0),
        }
        condition_metrics = _condition_metrics_from_counts(condition_counts)
        success_rate = success / total if total else 0.0
        accept_rate = total / screened_total if screened_total else 0.0
        return {
            "total": total,
            "success": success,
            "success_rate": success_rate,
            "screened_total": screened_total,
            "condition_rejected": condition_rejected,
            "condition_true_positive": condition_counts["true_positive"],
            "condition_false_positive": condition_counts["false_positive"],
            "condition_false_negative": condition_counts["false_negative"],
            "condition_true_negative": condition_counts["true_negative"],
            "condition_precision": condition_metrics["condition_precision"],
            "condition_recall": condition_metrics["condition_recall"],
            "accept_rate": accept_rate,
            "lcb_score": float(node_data.lcb_score),
            "feedback_count": len(node_data.feedbacks),
            "pending_feedback_count": self._new_feedback_count(node_data),
            "pending_rejected_feedback_count": self._pending_rejected_feedback_count(node_data),
            "archived_feedback_count": len(node_data.feedback_archive),
        }

    def _inspect_block_node(self, *, block_id: int, block_nid: str) -> SelectedBlockNode | None:
        try:
            return inspect_strategy_block_source(
                self.block_trees[block_id].content(block_nid),
                block_id=block_id,
                block_nid=block_nid,
                source_label=f"<block-{block_id}-{block_nid}-inspect>",
            )
        except Exception as exc:
            logger.warning(
                "Failed to inspect block %s:%s for visualization/logging: %s",
                block_id,
                block_nid,
                exc,
            )
            return None

    def _selected_block_node_from_tree(self, *, block_id: int, block_nid: str) -> SelectedBlockNode:
        inspected = inspect_strategy_block_source(
            self.block_trees[block_id].content(block_nid),
            block_id=block_id,
            block_nid=block_nid,
            source_label=f"<block-{block_id}-{block_nid}>",
        )
        metrics = self._node_metrics(block_id, block_nid)
        return SelectedBlockNode(
            block_id=inspected.block_id,
            block_nid=inspected.block_nid,
            class_name=inspected.class_name,
            mechanism=inspected.mechanism,
            source=inspected.source,
            selection_total=metrics["total"],
            selection_success=metrics["success"],
        )

    @staticmethod
    def _best_candidate_metric_rank(metrics: dict[str, Any]) -> tuple[float, float, float, float]:
        lcb_score = metrics.get("lcb_score")
        return (
            float(lcb_score) if isinstance(lcb_score, (int, float)) else float("-inf"),
            float(metrics.get("success_rate") or 0.0),
            float(metrics.get("accept_rate") or 0.0),
            float(metrics.get("total") or 0.0),
        )

    def _best_candidate_selected_nodes(
        self,
    ) -> tuple[list[SelectedBlockNode], dict[str, str], dict[str, dict[str, Any]]]:
        selected_nodes: list[SelectedBlockNode] = []
        selection: dict[str, str] = {}
        metrics_by_block: dict[str, dict[str, Any]] = {}

        for block_id, block_tree in enumerate(self.block_trees):
            best_nid: str | None = None
            best_rank: tuple[float, float, float, float, float] | None = None
            best_metrics: dict[str, Any] | None = None
            nodes = sorted(
                block_tree.tree.all_nodes(),
                key=lambda node: _node_identifier_sort_key(str(node.identifier)),
            )
            for node in nodes:
                node_data = getattr(node, "data", None)
                if node_data is None:
                    continue
                metrics = self._node_metrics(block_id, str(node.identifier))
                node_depth = float(block_tree.tree.depth(node.identifier))
                rank = (*self._best_candidate_metric_rank(metrics), node_depth)
                if best_rank is None or rank > best_rank:
                    best_nid = str(node.identifier)
                    best_rank = rank
                    best_metrics = metrics

            if best_nid is None or best_metrics is None:
                raise RuntimeError(f"No candidate nodes available for block {block_id}")

            selected_nodes.append(
                self._selected_block_node_from_tree(block_id=block_id, block_nid=best_nid)
            )
            selection[str(block_id)] = best_nid
            metrics_by_block[str(block_id)] = {
                "block_nid": best_nid,
                **best_metrics,
            }

        return selected_nodes, selection, metrics_by_block

    def _save_best_candidate_checkpoint(
        self,
        *,
        revision_count: int,
        reason: str,
    ) -> dict[str, Any]:
        selected_nodes, selection, metrics_by_block = self._best_candidate_selected_nodes()
        execution_mode = "threshold" if len(selected_nodes) == 1 else "competitive"
        program_source = build_context_program_source(
            selected_nodes,
            execution_mode=execution_mode,
            accept_threshold=self.accept_threshold,
            require_threshold_acceptance=(execution_mode == "threshold"),
        )
        revision_count_int = max(0, int(revision_count))
        name = "final.py" if reason == "training_complete" else f"revision_{revision_count_int:06d}.py"
        checkpoint_path = self.run_dir / "best_candidates" / name
        latest_path = self.run_dir / "best_candidate.py"
        _atomic_write_text(checkpoint_path, program_source)
        _atomic_write_text(latest_path, program_source)

        metadata = {
            "created_at": _utc_now_str(),
            "revision_count": revision_count_int,
            "reason": str(reason or "periodic_revision"),
            "selection_method": self.selection_method,
            "selection": selection,
            "selected_block_nodes": [node.runtime_dict() for node in selected_nodes],
            "metrics_by_block": metrics_by_block,
            "execution_mode": execution_mode,
            "accept_threshold": self.accept_threshold,
            "checkpoint_path": checkpoint_path.relative_to(self.run_dir).as_posix(),
            "latest_path": latest_path.relative_to(self.run_dir).as_posix(),
        }
        metadata_text = json.dumps(metadata, ensure_ascii=False, indent=2)
        _atomic_write_text(checkpoint_path.with_suffix(".json"), metadata_text)
        _atomic_write_text(self.run_dir / "best_candidate.json", metadata_text)
        logger.info(
            "Saved best candidate checkpoint after %s completed revisions: selection=%s path=%s",
            revision_count_int,
            selection,
            checkpoint_path,
        )
        return metadata

    def _maybe_save_periodic_best_candidate_checkpoint(self) -> None:
        interval = int(self.best_candidate_revision_interval or 0)
        if interval <= 0:
            return
        revision_count = int(self.revision_jobs_completed)
        if revision_count <= 0 or revision_count % interval != 0:
            return
        if self._last_best_candidate_revision_checkpoint == revision_count:
            return
        try:
            metadata = self._save_best_candidate_checkpoint(
                revision_count=revision_count,
                reason="periodic_revision",
            )
        except Exception as exc:
            if self.evaluate_revision_checkpoint is not None:
                self._checkpoints_to_evaluate.append(exc)
            logger.exception(
                "Failed to save best candidate checkpoint after %s completed revisions: %s",
                revision_count,
                exc,
            )
            self._emit_live_event(
                "best_candidate_save_failed",
                revision_count=revision_count,
                error=str(exc),
            )
            return
        if self.evaluate_revision_checkpoint is not None:
            checkpoint = self.run_dir / metadata["checkpoint_path"]
            self._checkpoints_to_evaluate.append(checkpoint.with_suffix(".json"))
        self._last_best_candidate_revision_checkpoint = revision_count
        self._emit_live_event(
            "best_candidate_saved",
            revision_count=revision_count,
            selection=dict(metadata.get("selection") or {}),
            checkpoint_path=metadata.get("checkpoint_path"),
        )

    async def _evaluate_pending_checkpoints(self) -> None:
        while self._checkpoints_to_evaluate:
            checkpoint = self._checkpoints_to_evaluate[0]
            if isinstance(checkpoint, Exception):
                raise RuntimeError("Failed to save checkpoint for scheduled evaluation") from checkpoint
            await self.evaluate_revision_checkpoint(checkpoint)
            self._checkpoints_to_evaluate.popleft()

    @staticmethod
    def _mutation_brief(mutation: dict[str, Any]) -> str:
        mutation_type = str(mutation.get("type") or "?")
        parameters = mutation.get("parameters") or {}
        if mutation_type == "SUB":
            return (
                f"SUB:{parameters.get('from', '?')}{parameters.get('pos', '?')}"
                f"{parameters.get('to', '?')}"
            )
        if mutation_type == "DEL":
            return f"DEL:{parameters.get('start', '?')}-{parameters.get('end', '?')}"
        if mutation_type == "INS":
            return f"INS:{parameters.get('pos', '?')}+{parameters.get('seq', '?')}"
        return mutation_type

    def _log_case_result(self, case: ContextCaseResult) -> None:
        applied = ", ".join(self._mutation_brief(item) for item in case.applied_mutations[:5]) or "none"
        activated = ",".join(str(item) for item in case.activated_blocks) or "none"
        logger.debug(
            "Case sample=%s context=%s action=%s success=%s score_delta=%s normalized_gain=%s activated_blocks=%s applied=%s generator_error=%s collisions=%s notes=%s",
            case.sample_id,
            case.context_id,
            case.action,
            case.improved,
            case.score_delta,
            case.normalized_score_gain,
            activated,
            applied,
            case.generator_error,
            len(case.block_collision_errors),
            _preview_text(case.generator_notes, limit=200),
        )

    @staticmethod
    def _collect_batch_metrics(
        cases: list[ContextCaseResult],
        feedback_groups: dict[tuple[int, str], list[BlockCaseFeedback]],
    ) -> dict[str, Any]:
        score_deltas = [float(case.score_delta) for case in cases if isinstance(case.score_delta, (int, float))]
        normalized_gains = [
            float(case.normalized_score_gain)
            for case in cases
            if isinstance(case.normalized_score_gain, (int, float))
        ]
        action_counts: dict[str, int] = defaultdict(int)
        trace_metrics: dict[tuple[int, str], dict[str, int]] = defaultdict(
            lambda: {
                "executed_ok_cases": 0,
                "not_executed_cases": 0,
                "trace_error_cases": 0,
            }
        )
        for case in cases:
            action_counts[Trainer._reported_case_action(case)] += 1
            for trace in case.block_execution_trace:
                block_id = int(trace.get("block_id", -1))
                block_nid = str(trace.get("block_nid", ""))
                if block_id < 0 or not block_nid:
                    continue
                item = trace_metrics[(block_id, block_nid)]
                if trace.get("error"):
                    item["trace_error_cases"] += 1
                elif trace.get("selected_for_execution") or trace.get("condition_triggered"):
                    item["executed_ok_cases"] += 1
                else:
                    item["not_executed_cases"] += 1

        block_metrics: list[dict[str, Any]] = []
        all_block_keys = sorted(set(feedback_groups) | set(trace_metrics))
        for block_id, block_nid in all_block_keys:
            feedback_group = feedback_groups.get((block_id, block_nid), [])
            summary = summarize_block_feedbacks(
                block_id=block_id,
                block_nid=block_nid,
                epoch=0,
                phase="batch",
                feedbacks=feedback_group,
            )
            trace_item = trace_metrics.get((block_id, block_nid), {})
            block_metrics.append(
                {
                    "block_id": block_id,
                    "block_nid": block_nid,
                    "screened_cases": summary.screened_cases,
                    "accepted_cases": summary.accepted_cases,
                    "rejected_cases": summary.rejected_cases,
                    "success_cases": summary.success_cases,
                    "executed_ok_cases": int(trace_item.get("executed_ok_cases", 0) or 0),
                    "not_executed_cases": int(trace_item.get("not_executed_cases", 0) or 0),
                    "accepted_accuracy": summary.accepted_accuracy,
                    "accept_rate": summary.accept_rate,
                    "mean_score_delta": summary.mean_score_delta,
                    "mean_normalized_score_gain": summary.mean_normalized_score_gain,
                    "collision_cases": summary.collision_cases,
                    "error_cases": summary.error_cases,
                    "trace_error_cases": int(trace_item.get("trace_error_cases", 0) or 0),
                    "no_mutation_cases": summary.no_mutation_cases,
                }
            )

        success_cases = sum(1 for case in cases if case.improved)
        return {
            "case_count": len(cases),
            "action_counts": dict(action_counts),
            "success_cases": success_cases,
            "improved_cases": success_cases,
            "mean_score_delta": round(_safe_mean(score_deltas), 4) if score_deltas else None,
            "median_score_delta": round(_safe_median(score_deltas), 4) if score_deltas else None,
            "mean_normalized_score_gain": (
                round(_safe_mean(normalized_gains), 6) if normalized_gains else None
            ),
            "block_metrics": block_metrics,
        }

    def _save_context_run_summary(
        self,
        *,
        sampled_context: SampledContext,
        cases: list[ContextCaseResult],
        batch_metrics: dict[str, Any],
        batch_label: str,
    ) -> None:
        decision_outcomes: dict[str, int] = defaultdict(int)
        for case in cases:
            decision_outcomes[
                self._decision_outcome_from_action(
                    case.action,
                    task_evaluation=case.task_evaluation,
                )
            ] += 1
        payload = {
            "epoch": self.epoch,
            "batch": batch_label,
            "context_id": sampled_context.context_id,
            "reward_backend": self._reward_backend_metadata(),
            "reward_decision_outcomes": dict(decision_outcomes),
            "selected_block_nodes": sampled_context.runtime_payload(),
            "batch_metrics": batch_metrics,
            "cases": [
                {
                    "sample_id": case.sample_id,
                    "action": self._reported_case_action(case),
                    "evaluation_success": case.improved,
                    "score_delta": case.score_delta,
                    "normalized_score_gain": case.normalized_score_gain,
                    "task_evaluation": dict(case.task_evaluation or {}),
                    "task_feedback_items": list(case.task_feedback_items or []),
                    "applied_mutations": case.applied_mutations,
                    "activated_blocks": case.activated_blocks,
                    "generator_error": case.generator_error,
                    "collision_count": len(case.block_collision_errors),
                    "notes": case.generator_notes,
                }
                for case in cases
            ],
        }
        path = self.run_dir / "epochs" / f"epoch_{self.epoch:03d}.{batch_label}.summary.json"
        _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))

    def _serialize_visual_tree_node(self, *, block_id: int, node_id: str) -> dict[str, Any]:
        block_tree = self.block_trees[block_id]
        node = block_tree.tree.get_node(node_id)
        if node is None:
            raise ValueError(f"Unknown node {node_id!r} for block {block_id}")

        node_data = node.data
        inspected = self._inspect_block_node(block_id=block_id, block_nid=node.identifier)
        sampling_state = self._node_sampling_state(block_id=block_id, block_nid=node.identifier)
        class_name = inspected.class_name if inspected is not None else "(invalid)"
        mechanism = inspected.mechanism if inspected is not None else ""
        payload: dict[str, Any] = {
            "data": [item.get("op") for item in node_data.op_list],
            "runs_history": dict(node_data.runs_history),
            "lcb_score": float(round(node_data.lcb_score, 4)),
            "accepted_accuracy": round(
                (
                    (node_data.runs_history.get("success", 0) or 0)
                    / (node_data.runs_history.get("total", 0) or 1)
                ),
                4,
            )
            if (node_data.runs_history.get("total", 0) or 0)
            else 0.0,
            "accept_rate": round(
                (
                    (node_data.runs_history.get("total", 0) or 0)
                    / (node_data.runs_history.get("screened_total", 0) or 1)
                ),
                4,
            )
            if (node_data.runs_history.get("screened_total", 0) or 0)
            else 0.0,
            "class_name": class_name,
            "mechanism": mechanism,
            "feedback_count": len(node_data.feedbacks),
            "pending_feedback_count": self._new_feedback_count(node_data),
            "pending_rejected_feedback_count": self._new_rejected_feedback_count(node_data),
            "new_feedback_count": self._new_feedback_count(node_data),
            "new_rejected_feedback_count": self._new_rejected_feedback_count(node_data),
            "completed_feedback_cursor": self._completed_feedback_cursor(node_data),
            "completed_rejected_feedback_cursor": self._completed_rejected_feedback_cursor(node_data),
            "archived_feedback_count": len(node_data.feedback_archive),
            "last_outcome": node_data.last_outcome,
            "last_sample_id": node_data.last_sample_id,
            "last_updated_at": node_data.last_updated_at,
            "last_selected": node_data.last_selected,
            "last_revision_status": node_data.last_revision_status,
            "last_report_path": node_data.last_report_path,
            "revision_history_count": self._revision_history_count(node_data),
            "latest_revision_analysis_path": self._latest_revision_analysis_path(node_data),
            "sampling_eligible": bool(sampling_state.get("eligible")),
            "sampling_ineligible_reasons": list(sampling_state.get("ineligible_reasons") or []),
            "sampling_backlog_units": int(sampling_state.get("backlog_units") or 0),
            "sampling_queued_or_running_revision_jobs": int(
                sampling_state.get("queued_or_running_revision_jobs") or 0
            ),
            "source_preview": _preview_text(node_data.current, limit=300),
            "source_path": f"blocks/{block_id}/{node.identifier}.py",
            "node_id": node.identifier,
            "block_id": block_id,
        }
        children = sorted(
            block_tree.tree.children(node.identifier),
            key=lambda child: int(child.identifier) if str(child.identifier).isdigit() else str(child.identifier),
        )
        if children:
            payload["children"] = [
                self._serialize_visual_tree_node(block_id=block_id, node_id=child.identifier)
                for child in children
            ]
        return {node.tag: payload}

    def _save_visualization_artifacts(self) -> None:
        payload = [
            self._serialize_visual_tree_node(block_id=block_id, node_id=block_tree.tree.root)
            for block_id, block_tree in enumerate(self.block_trees)
        ]
        path = self.run_dir / "op.yaml"
        _atomic_write_text(path, yaml.safe_dump(payload, allow_unicode=True, sort_keys=False))

    def _flow(self):
        if self.num_hop == 1:
            return SingleHopFlow(generator_mode="code")
        return MultiHopFlow(num_hop=self.num_hop, generator_mode="code")

    @staticmethod
    def _resolve_epoch_sample_size(
        target_epoch_sample_size: int,
        *,
        epoch: int,
        warmup_start_epoch_sample_size: int | None = None,
        warmup_epochs: int = 0,
    ) -> int:
        target = max(1, int(target_epoch_sample_size))
        if warmup_start_epoch_sample_size is None:
            return target
        warmup_epochs = max(0, int(warmup_epochs))
        if warmup_epochs <= 0:
            return target

        start = max(1, int(warmup_start_epoch_sample_size))
        if warmup_epochs == 1:
            return target
        if epoch <= 1:
            return start
        if epoch >= warmup_epochs:
            return target

        progress = (max(1, int(epoch)) - 1) / (warmup_epochs - 1)
        effective = round(start + (target - start) * progress)
        return max(1, int(effective))

    def _materialize_context(
        self,
        selections: list[SelectedBlockNode],
        *,
        phase: str,
        epoch: int,
        label: str,
        sampling_trace: list[dict[str, Any]] | None = None,
        execution_mode: str = "competitive",
        require_threshold_acceptance: bool = False,
        execute_rejected_conditions: bool = False,
        extra_metadata: dict[str, Any] | None = None,
    ) -> SampledContext:
        if execution_mode == "competitive" and not self._competitive_execution_deprecated_logged:
            logger.warning(
                "competitive execution_mode is deprecated. The active streaming forward path executes one accepted block per context via threshold mode."
            )
            self._competitive_execution_deprecated_logged = True
        code = build_context_program_source(
            selections,
            execution_mode=execution_mode,
            accept_threshold=self.accept_threshold,
            require_threshold_acceptance=require_threshold_acceptance,
            execute_rejected_conditions=execute_rejected_conditions,
        )
        metadata = {
            "phase": phase,
            "epoch": epoch,
            "selected_block_nodes": [selection.runtime_dict() for selection in selections],
            "sampling_trace": list(sampling_trace or []),
            "label": label,
            "execution_mode": execution_mode,
            "accept_threshold": self.accept_threshold,
            "require_threshold_acceptance": require_threshold_acceptance,
            "execute_rejected_conditions": execute_rejected_conditions,
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        program = self.registry.register_code(
            code,
            metadata=metadata,
        )
        path = self.run_dir / "contexts" / "programs" / f"{program.program_id}.py"
        _atomic_write_text(path, program.code)
        program.source_path = str(path)
        return SampledContext(
            context_id=program.program_id,
            program=program,
            selections=selections,
            sampling_trace=list(sampling_trace or []),
        )

    def _sample_block_bundle(
        self,
        *,
        phase: str,
        epoch: int,
        label: str = "sampled_blocks",
    ) -> SampledContext:
        selections: list[SelectedBlockNode] = []
        sampling_trace: list[dict[str, Any]] = []
        snapshot = self._sampling_eligibility_snapshot()
        blocks_by_id = {
            int(item.get("block_id")): item
            for item in list(snapshot.get("blocks") or [])
            if item.get("block_id") is not None
        }
        for block_id, block_tree in enumerate(self.block_trees):
            block_snapshot = blocks_by_id.get(block_id) or {}
            allowed_node_ids = {
                str(node_id)
                for node_id in list(block_snapshot.get("eligible_node_ids") or [])
            }
            if not allowed_node_ids:
                blocked_payload = self._sampling_blocked_payload(snapshot)
                raise RuntimeError(
                    "Cannot sample block bundle because block "
                    f"{block_id} has no eligible nodes. blocked={blocked_payload}"
                )
            ineligible_reasons_by_node = {
                str(node_state.get("block_nid")): list(node_state.get("ineligible_reasons") or [])
                for node_state in list(block_snapshot.get("nodes") or [])
                if not bool(node_state.get("eligible"))
            }
            nid, trace = block_tree.sample_with_trace(allowed_node_ids=allowed_node_ids)
            node_data = self.block_trees[block_id].data(nid)
            node_data.last_selected = _utc_now_str()
            selections.append(self._selected_block_node_from_tree(block_id=block_id, block_nid=nid))
            sampling_trace.append(
                {
                    "block_id": block_id,
                    "selected_nid": nid,
                    "trace": trace,
                    "eligibility": {
                        "eligible_node_ids": sorted(allowed_node_ids, key=_node_identifier_sort_key),
                        "blocked_node_ids": sorted(ineligible_reasons_by_node.keys(), key=_node_identifier_sort_key),
                        "ineligible_reasons_by_node": ineligible_reasons_by_node,
                    },
                }
            )
        sampled_context = SampledContext(
            context_id=f"{label}_{uuid.uuid4().hex[:10]}",
            program=None,
            selections=selections,
            sampling_trace=sampling_trace,
        )
        self._recent_sampled_contexts.appendleft(self._serialize_sampled_context(sampled_context))
        return sampled_context

    def _single_block_context(
        self,
        selection: SelectedBlockNode,
        *,
        phase: str,
        epoch: int,
        label: str,
        require_threshold_acceptance: bool = False,
        execute_rejected_conditions: bool = False,
        sampling_trace: list[dict[str, Any]] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> SampledContext:
        return self._materialize_context(
            [selection],
            phase=phase,
            epoch=epoch,
            label=label,
            sampling_trace=sampling_trace,
            execution_mode="threshold",
            require_threshold_acceptance=require_threshold_acceptance,
            execute_rejected_conditions=execute_rejected_conditions,
            extra_metadata=extra_metadata,
        )

    def _ensure_runtime_primitives(self) -> None:
        if self._total_case_semaphore is not None:
            return
        self._total_case_semaphore = asyncio.Semaphore(self.max_inflight_case_executions)
        self._revision_worker_semaphore = asyncio.Semaphore(self.max_revision_workers)

    async def _ensure_revision_backend_ready(self) -> dict[str, Any]:
        if self._revision_backend_info is not None:
            return dict(self._revision_backend_info)
        self._revision_backend_info = await self.revision_backend.preflight()
        return dict(self._revision_backend_info)

    @staticmethod
    def _training_record_stream(
        train_records: list[tuple[dict[str, Any], str]],
    ):
        if not train_records:
            return
        while True:
            shuffled = list(train_records)
            random.shuffle(shuffled)
            for item in shuffled:
                yield item

    async def _run_case_with_capacity(
        self,
        sampled_context: SampledContext,
        protein_data: dict[str, Any],
        seq: str,
        *,
        is_revision: bool,
    ) -> ContextCaseResult:
        self._ensure_runtime_primitives()
        assert self._total_case_semaphore is not None
        await self._total_case_semaphore.acquire()
        try:
            del is_revision
            return await self._run_case(sampled_context, protein_data, seq)
        finally:
            self._total_case_semaphore.release()

    async def _run_case(
        self,
        sampled_context: SampledContext,
        protein_data: dict[str, Any],
        seq: str,
    ) -> ContextCaseResult:
        if sampled_context.program is None:
            raise RuntimeError("sampled_context.program is required for forward execution")
        program_metadata = dict(sampled_context.program.metadata or {})
        prefetched_wild_type_bundle = program_metadata.get("prefetched_wild_type_bundle")
        shared = {
            "protein_data": self._normalize_protein_data(protein_data),
            "seq": seq if isinstance(seq, str) else "",
            "generator_program_path": sampled_context.program.source_path,
            "generator_mode": "code",
            "selected_block_nodes": sampled_context.runtime_payload(),
            "sampled_context": sampled_context.runtime_payload(),
            "lm_responses": {},
        }
        if isinstance(prefetched_wild_type_bundle, dict):
            shared["prefetched_wild_type_bundle"] = prefetched_wild_type_bundle
        structure_artifact = (
            self._stage_structure_artifact(prefetched_wild_type_bundle.get("runtime_structure"))
            if isinstance(prefetched_wild_type_bundle, dict)
            else {}
        )
        action = await self._flow().run_async(shared)
        evaluation = _normalize_task_mapping(
            deepcopy(shared.get("evaluation") or shared.get("task_evaluation"))
        )
        task_evaluation = _normalize_task_mapping(
            deepcopy(shared.get("task_evaluation") or evaluation)
        )
        backend_extensions = _extract_backend_extensions_mapping(
            deepcopy(shared.get("backend_extensions"))
        )
        stability = shared.get("stability_results") or {}
        energy_profile = _extract_energy_profile_from_task_artifacts(
            deepcopy(shared.get("task_artifacts")),
            fallback=deepcopy(shared.get("energy_profile")),
        )
        reward_result = shared.get("reward_result")
        task_feedback_items = _normalize_task_feedback_items(
            deepcopy(
                shared.get("task_feedback_items")
                or evaluation.get("task_feedback_items")
                or shared.get("task_feedback")
                or []
            )
        )
        score_delta = _extract_score_delta(
            evaluation or task_evaluation,
            fallback=(
                shared.get("score_delta")
                if isinstance(shared.get("score_delta"), (int, float))
                else (
                    getattr(reward_result, "delta", None)
                    if isinstance(getattr(reward_result, "delta", None), (int, float))
                    else stability.get("ddg")
                )
            ),
        )
        normalized_score_gain = _extract_normalized_score_gain(evaluation or task_evaluation)
        if normalized_score_gain is None and isinstance(shared.get("evaluation_signal"), (int, float)):
            normalized_score_gain = float(shared.get("evaluation_signal"))
        raw_baseline_payload = (
            deepcopy(getattr(reward_result, "raw_baseline_payload", {}) or {})
            if reward_result is not None
            else deepcopy(backend_extensions.get("raw_baseline_payload") or {})
        )
        raw_candidate_payload = (
            deepcopy(getattr(reward_result, "raw_candidate_payload", {}) or {})
            if reward_result is not None
            else deepcopy(backend_extensions.get("raw_candidate_payload") or {})
        )
        return ContextCaseResult(
            sample_id=_sample_id_from_protein_data(shared.get("protein_data", {})),
            context_id=sampled_context.context_id,
            action=action or "unknown",
            ddg=score_delta,
            mutations=list(shared.get("mutations") or []),
            applied_mutations=list(shared.get("applied_mutation_json") or []),
            protein_data=shared.get("protein_data") or {},
            seq=shared.get("seq") or "",
            selected_block_nodes=list(shared.get("selected_block_nodes") or sampled_context.runtime_payload()),
            activated_blocks=list(shared.get("activated_blocks") or []),
            block_execution_trace=list(shared.get("block_execution_trace") or []),
            block_collision_errors=list(shared.get("block_collision_errors") or []),
            generator_error=shared.get("generator_error"),
            generator_notes=str(shared.get("generator_notes") or ""),
            generator_stdout=str(shared.get("generator_stdout") or ""),
            generator_stderr=str(shared.get("generator_stderr") or ""),
            energy_deltas=_energy_deltas_from_profile(energy_profile),
            stability_scores=_stability_scores_payload(stability),
            energy_profile_totals=_energy_profile_totals_payload(energy_profile),
            raw_baseline_payload=raw_baseline_payload,
            raw_candidate_payload=raw_candidate_payload,
            modified_seq=(
                str(shared.get("modified_seq"))
                if shared.get("modified_seq") is not None
                else None
            ),
            generator_input=deepcopy(shared.get("generator_input") or {}),
            structure_artifact=structure_artifact,
            mutation_err_info=list(shared.get("mutation_err_info") or []),
            mutation_warning_info=list(shared.get("mutation_warning_info") or []),
            score_delta=score_delta,
            sample_group_id=program_metadata.get("sample_group_id"),
            task_evaluation=task_evaluation,
            task_feedback_items=task_feedback_items,
            normalized_score_gain=normalized_score_gain,
        )

    @staticmethod
    def _report_for_feedback(feedback: BlockCaseFeedback) -> str:
        condition_score = feedback.execution_trace.get("condition_score")
        acceptance_reason = feedback.execution_trace.get("acceptance_reason") or "n/a"
        trajectory_summary = summarize_trace_attribution(feedback.execution_trace)
        evaluation_success = feedback.evaluation_success
        task_evaluation_payload = dict(feedback.task_evaluation or {})
        task_feedback_items = list(feedback.task_feedback_items or [])
        rosetta_summary = _rosetta_summary_sentence(
            stability_scores=feedback.stability_scores,
        )
        rosetta_term_lines = _rosetta_term_lines(
            energy_profile_totals=feedback.energy_profile_totals,
            energy_deltas=feedback.energy_deltas,
            limit=None,
        )
        trajectory_lines = [
            (
                f"- [{event.get('index', '?')}] {event.get('stage', 'unknown')} "
                f"status={event.get('status', 'unknown')} "
                f"message={event.get('message', '')} "
                f"data={json.dumps(event.get('data'), ensure_ascii=False, default=str)}"
            )
            for event in feedback.execution_trace.get("trajectory", [])
        ] or ["- no trajectory events"]
        visible_input = _block_visible_input_for_report(feedback)
        original_sequence = str(feedback.seq or "")
        modified_sequence = (
            feedback.seq if feedback.action_label == "no_mutation" and feedback.modified_seq is None else feedback.modified_seq
        )
        sequence_diff = _sequence_diff_summary(original_sequence, modified_sequence)
        trace_proposed_mutations = list(feedback.execution_trace.get("proposed_mutations") or [])
        trace_accepted_mutations = list(feedback.execution_trace.get("accepted_mutations") or [])
        selection_rankings = list(feedback.execution_trace.get("selection_rankings") or [])
        collision_errors = list(feedback.execution_trace.get("collision_errors") or [])
        dropped_due_to_limit = list(feedback.execution_trace.get("dropped_due_to_limit") or [])
        report_lines = [
            f"# Block Feedback Report: {feedback.block_id}:{feedback.block_nid}",
            "",
            "## Sample Snapshot",
            f"- source_phase: `{feedback.source_phase}`",
            f"- action_label: `{feedback.action_label}`",
            f"- sequence_changed: `{str(bool(sequence_diff.get('changed'))).lower()}`",
            f"- sequence_length_before: `{len(original_sequence)}`",
            f"- sequence_length_after: `{len(modified_sequence) if modified_sequence is not None else 'null'}`",
            "",
            *_sequence_block_lines("Original Sequence", original_sequence),
            "",
            *_sequence_block_lines("Modified Sequence", modified_sequence),
            "",
            "## Block Visible Input",
            "```json",
            _json_block(visible_input),
            "```",
            "",
            "## Mutation Application",
            f"- proposed_mutation_count: `{len(feedback.proposed_mutations)}`",
            f"- applied_mutation_count: `{len(feedback.applied_mutations)}`",
            f"- generator_error: `{feedback.generator_error}`",
            f"- collision_error: `{feedback.collision_error}`",
            "",
            "### Proposed Mutations",
            "```json",
            _json_block(feedback.proposed_mutations),
            "```",
            "",
            "### Applied Mutations",
            "```json",
            _json_block(feedback.applied_mutations),
            "```",
            "",
            "### Mutation Errors",
            "```json",
            _json_block(list(feedback.mutation_err_info or [])),
            "```",
            "",
            "### Mutation Warnings",
            "```json",
            _json_block(list(feedback.mutation_warning_info or [])),
            "```",
            "",
            "### Sequence Diff Summary",
            "```json",
            _json_block(sequence_diff),
            "```",
            "",
            "## Runtime Evidence",
            f"- condition_triggered: `{feedback.condition_triggered}`",
            f"- condition_score: `{condition_score}`",
            f"- acceptance_reason: `{acceptance_reason}`",
            f"- trajectory_digest: `{feedback.trajectory_digest}`",
            f"- attribution_uncertain: `{str(bool(feedback.attribution_uncertain)).lower()}`",
            f"- selection_reason: `{feedback.execution_trace.get('selection_reason')}`",
            "",
            "### Input Overview",
            "```json",
            _json_block(feedback.execution_trace.get("input_overview") or {}),
            "```",
            "",
            "### Selection Rankings",
            "```json",
            _json_block(selection_rankings),
            "```",
            "",
            "### Collision Errors",
            "```json",
            _json_block(collision_errors),
            "```",
            "",
            "### Dropped Due To Limit",
            "```json",
            _json_block(dropped_due_to_limit),
            "```",
            "",
            "### Trace Proposed Mutations",
            "```json",
            _json_block(trace_proposed_mutations),
            "```",
            "",
            "### Trace Accepted Mutations",
            "```json",
            _json_block(trace_accepted_mutations),
            "```",
            "",
            "## Trajectory Attribution",
            f"- reported_event_count: `{trajectory_summary['reported_event_count']}`",
            f"- data_event_count: `{trajectory_summary['data_event_count']}`",
            f"- structure_evidence_stages: `{trajectory_summary['structure_stages']}`",
            f"- condition_evidence_stages: `{trajectory_summary['condition_stages']}`",
            f"- action_evidence_stages: `{trajectory_summary['action_stages']}`",
            "",
            "### Structure Evidence",
            *(
                [f"- {line}" for line in trajectory_summary["structure_evidence"]]
                or ["- no structure evidence recorded"]
            ),
            "",
            "### Condition Evidence",
            *(
                [f"- {line}" for line in trajectory_summary["condition_evidence"]]
                or ["- no condition evidence recorded"]
            ),
            "",
            "### Action Evidence",
            *(
                [f"- {line}" for line in trajectory_summary["action_evidence"]]
                or ["- no action evidence recorded"]
            ),
            "",
            "### Attribution Gaps",
            *(
                [f"- {issue}" for issue in trajectory_summary["issues"]]
                or ["- no obvious attribution gap detected from logged trajectory"]
            ),
            "",
            "## Trajectory",
            *trajectory_lines,
        ]
        if feedback.action_label != "condition_rejected":
            report_lines.extend(
                [
                    "",
                    "## Task Evaluation",
                    f"- evaluation_success: `{evaluation_success}`",
                    f"- score_delta: `{feedback.score_delta}`",
                    f"- normalized_score_gain: `{feedback.normalized_score_gain}`",
                    "",
                    "### Task Evaluation Payload",
                    "```json",
                    _json_block(task_evaluation_payload),
                    "```",
                    "",
                    "### Task Feedback Items",
                    "```json",
                    _json_block(task_feedback_items),
                    "```",
                ]
            )
            has_rosetta_posthoc = bool(feedback.stability_scores or feedback.energy_profile_totals)
            if has_rosetta_posthoc:
                rosetta_section = [
                    "",
                    "## Post-hoc Rosetta Validation",
                    f"- score_delta: `{feedback.score_delta}`",
                    f"- stability_score_before_mutation: `{_format_optional_metric(feedback.stability_scores.get('ori_stability_score'))}`",
                    f"- stability_score_after_mutation: `{_format_optional_metric(feedback.stability_scores.get('mod_stability_score'))}`",
                    f"- post_hoc_summary: {rosetta_summary}",
                    "- attribution_boundary: These Rosetta signals were produced after mutation proposal/validation. They are diagnostics only and must not be required by runtime block code.",
                    "",
                    "### Stability Scores",
                    "```json",
                    _json_block(feedback.stability_scores),
                    "```",
                    "",
                    "### Energy Profile Totals",
                    "```json",
                    _json_block(feedback.energy_profile_totals),
                    "```",
                    "",
                    "### Detailed Reward Terms",
                    *rosetta_term_lines,
                ]
                report_lines.extend(rosetta_section)
        report_lines.extend(
            [
                "",
                "## Evidence Provenance",
                "- original_sequence: runtime input sequence captured from the case payload.",
                "- modified_sequence: emitted by mutation application when action execution reached ApplyMutations; null when no modified sequence was produced.",
                "- block_visible_input: filtered from runtime-visible generator_input fields only (`sequence`, `protein_data`, `constraints`, `objective`, `task_artifacts`); stability compatibility may additionally expose top-level `wild_type_structure`.",
                "- sequence_diff_summary: deterministic diff derived from `original_sequence` and `modified_sequence`.",
                "- runtime_evidence: copied from the recorded block execution trace without inventing new values.",
                "- task_evaluation: copied from task adapter outputs and flow-shared evaluation payloads.",
                "- post_hoc_rosetta_validation: included only when Rosetta-specific diagnostics are present.",
                "",
                "## Conclusion",
                feedback.feedback_text,
            ]
        )
        return "\n".join(report_lines)

    def _build_screening_feedback(
        self,
        *,
        selection: SelectedBlockNode,
        context_id: str,
        protein_data: dict[str, Any],
        seq: str,
        screening_result: dict[str, Any],
        wild_type_structure: dict[str, Any] | None = None,
        structure_artifact: dict[str, Any] | None = None,
        source_phase: str = "screen",
    ) -> BlockCaseFeedback:
        trace = dict(screening_result.get("trace") or {})
        execution_trace = _build_execution_trace_feedback(trace)
        trajectory_digest = _trajectory_digest(execution_trace)
        generator_error = str(trace.get("error")) if trace.get("error") else None
        feedback = BlockCaseFeedback(
            sample_id=_sample_id_from_protein_data(protein_data),
            context_id=context_id,
            block_id=selection.block_id,
            block_nid=selection.block_nid,
            mechanism=selection.mechanism,
            condition_triggered=False,
            action_label="condition_rejected",
            proposed_mutations=[],
            applied_mutations=[],
            ddg=None,
            energy_deltas={},
            stability_scores={},
            energy_profile_totals={},
            generator_error=generator_error,
            collision_error=None,
            feedback_text=self._feedback_text_for_block(
                case=None,
                block_id=selection.block_id,
                mechanism=selection.mechanism,
                action_label="condition_rejected",
                proposed_mutations=[],
                applied_mutations=[],
                collision_error=None,
                generator_error=generator_error,
                execution_trace=execution_trace,
                trajectory_digest=trajectory_digest,
                attribution_uncertain=False,
            ),
            execution_trace=execution_trace,
            trajectory_digest=trajectory_digest,
            attribution_uncertain=False,
            protein_data=self._normalize_protein_data(protein_data),
            seq=seq,
            modified_seq=None,
            generator_input=self._screening_input(
                protein_data,
                seq,
                wild_type_structure=wild_type_structure,
            ),
            structure_artifact=dict(structure_artifact or {}),
            mutation_err_info=[],
            mutation_warning_info=[],
            selected_block_nodes=[selection.runtime_dict()],
            source_phase=source_phase,
        )
        feedback.report_path = self._write_feedback_report(feedback)
        return feedback

    def _build_block_feedbacks(
        self,
        case: ContextCaseResult,
        *,
        source_phase: str = "forward",
    ) -> list[BlockCaseFeedback]:
        feedbacks: list[BlockCaseFeedback] = []
        for trace in case.block_execution_trace:
            acceptance_reason = str(trace.get("acceptance_reason") or "")
            is_condition_rejected = acceptance_reason == "rejected_below_threshold"
            forced_execution = bool(trace.get("forced_execution"))
            condition_rejected_without_execution = (
                is_condition_rejected and not bool(trace.get("selected_for_execution"))
            )
            if not trace.get("condition_triggered") and not trace.get("error") and not is_condition_rejected:
                continue

            block_id = int(trace["block_id"])
            block_nid = str(trace["block_nid"])
            proposed_mutations = list(trace.get("proposed_mutations") or [])
            applied_mutations = [
                mutation
                for mutation in case.applied_mutations
                if int(mutation.get("block_id", -1)) == block_id
                and str(mutation.get("block_nid", "")) == block_nid
            ]
            collision_errors = trace.get("collision_errors") or []

            generator_error = None
            collision_error = None
            if condition_rejected_without_execution:
                action_label = "condition_rejected"
                if trace.get("error"):
                    generator_error = str(trace["error"])
            elif trace.get("error"):
                generator_error = str(trace["error"])
                action_label = "generator_error"
            elif collision_errors and not applied_mutations:
                collision_error = "; ".join(
                    "dropped " + str(item["mutation"]["type"]) + " due to duplicate with block "
                    + str(item["kept_block_id"]) + ":" + str(item["kept_block_nid"])
                    for item in collision_errors
                )
                action_label = "collision_dropped"
            elif trace.get("selected_for_execution") and not proposed_mutations:
                action_label = "no_mutation"
            elif applied_mutations:
                action_label = "stability_improved" if case.improved else "stability_declined"
            else:
                action_label = "stability_declined"

            execution_trace = _build_execution_trace_feedback(trace)
            trajectory_digest = _trajectory_digest(execution_trace)
            is_rejected_only_feedback = action_label == "condition_rejected"
            feedback = BlockCaseFeedback(
                sample_id=case.sample_id,
                context_id=case.context_id,
                block_id=block_id,
                block_nid=block_nid,
                mechanism=str(trace.get("mechanism", "") or ""),
                condition_triggered=bool(trace.get("condition_triggered")),
                action_label=action_label,
                proposed_mutations=proposed_mutations,
                applied_mutations=applied_mutations,
                ddg=None if is_rejected_only_feedback else case.ddg,
                energy_deltas={} if is_rejected_only_feedback else case.energy_deltas,
                stability_scores={} if is_rejected_only_feedback else case.stability_scores,
                energy_profile_totals={} if is_rejected_only_feedback else case.energy_profile_totals,
                raw_baseline_payload={} if is_rejected_only_feedback else case.raw_baseline_payload,
                raw_candidate_payload={} if is_rejected_only_feedback else case.raw_candidate_payload,
                generator_error=generator_error,
                collision_error=collision_error,
                feedback_text=self._feedback_text_for_block(
                    case=None if is_rejected_only_feedback else case,
                    block_id=block_id,
                    mechanism=str(trace.get("mechanism", "") or ""),
                    action_label=action_label,
                    proposed_mutations=proposed_mutations,
                    applied_mutations=applied_mutations,
                    collision_error=collision_error,
                    generator_error=generator_error,
                    execution_trace=execution_trace,
                    trajectory_digest=trajectory_digest,
                    attribution_uncertain=False,
                ),
                execution_trace=execution_trace,
                trajectory_digest=trajectory_digest,
                attribution_uncertain=False,
                protein_data=case.protein_data,
                seq=case.seq,
                modified_seq=case.seq if action_label == "no_mutation" else case.modified_seq,
                generator_input=deepcopy(case.generator_input),
                structure_artifact=deepcopy(case.structure_artifact),
                mutation_err_info=list(case.mutation_err_info),
                mutation_warning_info=list(case.mutation_warning_info),
                score_delta=None if is_rejected_only_feedback else case.score_delta,
                selected_block_nodes=case.selected_block_nodes,
                source_phase=source_phase,
                task_evaluation={} if is_rejected_only_feedback else dict(case.task_evaluation),
                task_feedback_items=(
                    [] if is_rejected_only_feedback else list(case.task_feedback_items)
                ),
                normalized_score_gain=(
                    None if is_rejected_only_feedback else case.normalized_score_gain
                ),
                forced_execution=forced_execution,
                condition_accepted=bool(trace.get("condition_triggered")),
            )
            feedback.report_path = self._write_feedback_report(feedback)
            feedbacks.append(feedback)

        if feedbacks or not case.generator_error:
            return feedbacks

        for selected in case.selected_block_nodes:
            block_id = int(selected.get("block_id", -1))
            block_nid = str(selected.get("block_nid", "") or "")
            if block_id < 0 or not block_nid:
                continue
            mechanism = str(selected.get("mechanism", "") or "")
            execution_trace = _fallback_execution_trace(case)
            trajectory_digest = _trajectory_digest(execution_trace)
            feedback = BlockCaseFeedback(
                sample_id=case.sample_id,
                context_id=case.context_id,
                block_id=block_id,
                block_nid=block_nid,
                mechanism=mechanism,
                condition_triggered=False,
                action_label="generator_error",
                proposed_mutations=[],
                applied_mutations=[],
                ddg=case.ddg,
                energy_deltas=case.energy_deltas,
                stability_scores=case.stability_scores,
                energy_profile_totals=case.energy_profile_totals,
                raw_baseline_payload=case.raw_baseline_payload,
                raw_candidate_payload=case.raw_candidate_payload,
                generator_error=case.generator_error,
                collision_error=None,
                feedback_text=self._feedback_text_for_block(
                    case=case,
                    block_id=block_id,
                    mechanism=mechanism,
                    action_label="generator_error",
                    proposed_mutations=[],
                    applied_mutations=[],
                    collision_error=None,
                    generator_error=case.generator_error,
                    execution_trace=execution_trace,
                    trajectory_digest=trajectory_digest,
                    attribution_uncertain=True,
                ),
                execution_trace=execution_trace,
                trajectory_digest=trajectory_digest,
                attribution_uncertain=True,
                protein_data=case.protein_data,
                seq=case.seq,
                modified_seq=case.modified_seq,
                generator_input=deepcopy(case.generator_input),
                structure_artifact=deepcopy(case.structure_artifact),
                mutation_err_info=list(case.mutation_err_info),
                mutation_warning_info=list(case.mutation_warning_info),
                score_delta=case.score_delta,
                selected_block_nodes=case.selected_block_nodes,
                source_phase=source_phase,
                task_evaluation=dict(case.task_evaluation),
                task_feedback_items=list(case.task_feedback_items),
                normalized_score_gain=case.normalized_score_gain,
            )
            feedback.report_path = self._write_feedback_report(feedback)
            feedbacks.append(feedback)
        return feedbacks

    def _write_feedback_report(self, feedback: BlockCaseFeedback) -> str:
        sample_token = _safe_filename_token(feedback.sample_id, fallback="sample")
        phase_token = _safe_filename_token(feedback.source_phase, fallback="phase")
        report_name = (
            f"{phase_token}.{sample_token}.{feedback.context_id}."
            f"{feedback.block_id}.{feedback.block_nid}.md"
        )
        report_path = (
            self.run_dir
            / "feedback_reports"
            / f"block_{feedback.block_id}"
            / feedback.block_nid
            / report_name
        )
        _atomic_write_text(report_path, self._report_for_feedback(feedback))
        return str(report_path)

    @staticmethod
    def _feedback_text_for_block(
        *,
        case: ContextCaseResult | None,
        block_id: int,
        mechanism: str,
        action_label: str,
        proposed_mutations: list[dict[str, Any]],
        applied_mutations: list[dict[str, Any]],
        collision_error: str | None,
        generator_error: str | None,
        execution_trace: dict[str, Any],
        trajectory_digest: str,
        attribution_uncertain: bool,
    ) -> str:
        top_energy_terms = ""
        rosetta_summary = ""
        evaluation_success: bool | None = None
        if case is not None:
            top_energy_terms = "; ".join(
                line[2:]
                for line in _rosetta_term_lines(
                    energy_profile_totals=case.energy_profile_totals,
                    energy_deltas=case.energy_deltas,
                    limit=4,
                )
            )
            rosetta_summary = _rosetta_summary_sentence(
                stability_scores=case.stability_scores,
            )
            evaluation_success = _extract_task_success(
                case.task_evaluation,
                action_label=action_label,
            )
        else:
            evaluation_success = _extract_task_success(
                None,
                action_label=action_label,
            )
        error_stage = execution_trace.get("error_stage") or "unknown"
        trajectory_note = f" trajectory={trajectory_digest}"
        acceptance_reason = execution_trace.get("acceptance_reason") or "n/a"
        forced_prefix = (
            "The block was rejected by the threshold gate but still executed for training feedback. "
            if execution_trace.get("forced_execution")
            else ""
        )
        if action_label == "condition_rejected":
            return (
                "The block was screened independently and rejected by the threshold gate before action execution. "
                f"block={block_id} mechanism={mechanism} condition_score={execution_trace.get('condition_score')} "
                f"acceptance_reason={acceptance_reason}"
                + (f" error={generator_error}" if generator_error else "")
                + trajectory_note
            )
        if evaluation_success is True:
            return (
                forced_prefix
                + "The block produced mutations, "
                "and the task evaluation marked it successful. "
                f"block={block_id} mechanism={mechanism} "
                f"applied_mutations={applied_mutations} {rosetta_summary} top_reward_terms={top_energy_terms} "
                "Any Rosetta scores shown here are post-hoc attribution signals only."
                f"{trajectory_note}"
            )
        if action_label == "collision_dropped":
            return (
                forced_prefix
                + "The block's proposed mutations collided with mutations already kept, "
                f"so the block contributed no final change. block={block_id} mechanism={mechanism} "
                f"proposed_mutations={proposed_mutations} collision={collision_error}"
                f"{trajectory_note}"
            )
        if action_label == "generator_error":
            if attribution_uncertain:
                return (
                    "The context program failed before block-level tracing completed, so attribution remains uncertain. "
                    f"block={block_id} mechanism={mechanism} error_stage={error_stage} error={generator_error}{trajectory_note}"
                )
            return (
                "The block reached execution but failed before producing a valid final result. "
                f"block={block_id} mechanism={mechanism} proposed_mutations={proposed_mutations} "
                f"error_stage={error_stage} error={generator_error}"
                f"{trajectory_note}"
            )
        if action_label == "no_mutation":
            return (
                forced_prefix
                + "The block decided not to emit any mutation. "
                f"block={block_id} mechanism={mechanism} {rosetta_summary}"
                f"{trajectory_note}"
            )
        return (
            forced_prefix
            + "The block executed, but the task evaluation did not mark it successful. "
            f"block={block_id} mechanism={mechanism} proposed_mutations={proposed_mutations} applied_mutations={applied_mutations} "
            f"{rosetta_summary} top_reward_terms={top_energy_terms} "
            "Any Rosetta scores shown here are post-hoc attribution signals only."
            f"{trajectory_note}"
        )

    def _record_block_feedbacks(self, feedbacks: list[BlockCaseFeedback]) -> None:
        for feedback in feedbacks:
            node_data = self.block_trees[feedback.block_id].data(feedback.block_nid)
            record = asdict(feedback)
            runs_history = node_data.runs_history
            for key, default in (
                ("total", 0),
                ("success", 0),
                ("screened_total", 0),
                ("condition_rejected", 0),
                ("condition_true_positive", 0),
                ("condition_false_positive", 0),
                ("condition_false_negative", 0),
                ("condition_true_negative", 0),
                ("no_mutation_cases", 0),
                ("collision_cases", 0),
                ("error_cases", 0),
                ("potential", 0.0),
            ):
                runs_history.setdefault(key, default)
            runs_history["screened_total"] += 1
            if not feedback.condition_triggered:
                runs_history["condition_rejected"] += 1
            condition_count_key = {
                "true_positive": "condition_true_positive",
                "false_positive": "condition_false_positive",
                "false_negative": "condition_false_negative",
                "true_negative": "condition_true_negative",
            }.get(str(feedback.condition_outcome or ""))
            if condition_count_key:
                runs_history[condition_count_key] += 1
            if feedback.action_label == "condition_rejected":
                if self._is_auxiliary_rejected_feedback_candidate(feedback):
                    evicted_feedbacks = self._store_auxiliary_rejected_feedback(node_data, record)
                    if evicted_feedbacks:
                        self._archive_feedbacks(evicted_feedbacks, consumed_by_revision=False)
                else:
                    self._archive_feedbacks([record], consumed_by_revision=False)
            else:
                node_data.feedbacks.append(record)
                runs_history["total"] += 1
                if feedback.evaluation_success:
                    runs_history["success"] += 1
            if feedback.action_label == "no_mutation":
                runs_history["no_mutation_cases"] += 1
            if feedback.action_label == "collision_dropped":
                runs_history["collision_cases"] += 1
            if feedback.generator_error:
                runs_history["error_cases"] += 1
            node_data.last_outcome = feedback.action_label
            node_data.last_sample_id = feedback.sample_id
            node_data.last_updated_at = _utc_now_str()
            node_data.last_report_path = feedback.report_path
        self._cleanup_staged_structure_cache()

    @staticmethod
    def _feedback_archive_record(
        feedback: BlockCaseFeedback | dict[str, Any],
        *,
        consumed_by_revision: bool,
    ) -> dict[str, Any]:
        feedback_obj = feedback if isinstance(feedback, BlockCaseFeedback) else BlockCaseFeedback(**feedback)
        return {
            "sample_id": feedback_obj.sample_id,
            "context_id": feedback_obj.context_id,
            "block_id": feedback_obj.block_id,
            "block_nid": feedback_obj.block_nid,
            "action_label": feedback_obj.action_label,
            "score_delta": feedback_obj.score_delta,
            "evaluation_success": feedback_obj.evaluation_success,
            "report_path": feedback_obj.report_path,
            "source_phase": feedback_obj.source_phase,
            "consumed_by_revision": consumed_by_revision,
            "archived_at": _utc_now_str(),
        }

    def _archive_feedbacks(
        self,
        feedbacks: list[BlockCaseFeedback] | list[dict[str, Any]],
        *,
        consumed_by_revision: bool,
    ) -> None:
        for feedback in feedbacks:
            feedback_obj = feedback if isinstance(feedback, BlockCaseFeedback) else BlockCaseFeedback(**feedback)
            node_data = self.block_trees[feedback_obj.block_id].data(feedback_obj.block_nid)
            node_data.feedback_archive.append(
                self._feedback_archive_record(
                    feedback_obj,
                    consumed_by_revision=consumed_by_revision,
                )
            )
            node_data.last_report_path = feedback_obj.report_path or node_data.last_report_path
            node_data.last_updated_at = _utc_now_str()

    def _ready_block_nodes(self) -> list[tuple[int, str]]:
        ready: list[tuple[int, str, int, int, int]] = []
        queued_or_running_jobs = self._queued_or_running_revision_jobs_by_node()
        for block_id, block_tree in enumerate(self.block_trees):
            for node in block_tree.tree.all_nodes():
                data = getattr(node, "data", None)
                if data is None:
                    continue
                pending_feedback_count = self._new_feedback_count(data)
                if pending_feedback_count >= self.block_feedback_threshold and not self._node_has_active_revision_job(
                    block_id=block_id,
                    block_nid=node.identifier,
                    queued_or_running_jobs=queued_or_running_jobs,
                ):
                    ready.append(
                        (
                            block_id,
                            node.identifier,
                            int(block_tree.tree.depth(node.identifier)),
                            pending_feedback_count,
                            len(getattr(data, "feedback_archive", []) or []),
                        )
                    )
        ready.sort(
            key=lambda item: (
                -item[2],
                -item[3],
                -item[4],
                item[0],
                _node_identifier_sort_key(item[1]),
            )
        )
        return [(block_id, node_id) for block_id, node_id, *_rest in ready]

    def _save_feedback_summary(
        self,
        summary: BlockFeedbackSummary,
        *,
        suffix: str | None = None,
    ) -> None:
        stem = self._artifact_stem(
            f"block_{summary.block_id}.{summary.block_nid}.{summary.phase}.e{summary.epoch:03d}",
            suffix=suffix,
        )
        path = self.run_dir / "feedback" / f"{stem}.json"
        _atomic_write_text(path, json.dumps(summary.to_run_record(), ensure_ascii=False, indent=2))

    def _save_blocks(self) -> None:
        metrics: list[dict[str, Any]] = []
        for block_id, block_tree in enumerate(self.block_trees):
            block_dir = self.run_dir / "blocks" / str(block_id)
            block_dir.mkdir(parents=True, exist_ok=True)
            for node in block_tree.tree.all_nodes():
                data = getattr(node, "data", None)
                if data is None:
                    continue
                _atomic_write_text(block_dir / f"{node.identifier}.py", data.current)
                runs_history = getattr(data, "runs_history", {}) or {}
                total = runs_history.get("total", 0) or 0
                success = runs_history.get("success", 0) or 0
                screened_total = runs_history.get("screened_total", 0) or 0
                accepted_accuracy = success / total if total else 0.0
                accept_rate = total / screened_total if screened_total else 0.0
                condition_counts = {
                    "true_positive": int(runs_history.get("condition_true_positive", 0) or 0),
                    "false_positive": int(runs_history.get("condition_false_positive", 0) or 0),
                    "false_negative": int(runs_history.get("condition_false_negative", 0) or 0),
                    "true_negative": int(runs_history.get("condition_true_negative", 0) or 0),
                }
                condition_metrics = _condition_metrics_from_counts(condition_counts)
                metrics.append(
                    {
                        "block_id": block_id,
                        "nid": node.identifier,
                        "accepted_accuracy": accepted_accuracy,
                        "accept_rate": accept_rate,
                        "lcb_score": getattr(data, "lcb_score", None),
                        "condition_true_positive": condition_counts["true_positive"],
                        "condition_false_positive": condition_counts["false_positive"],
                        "condition_false_negative": condition_counts["false_negative"],
                        "condition_true_negative": condition_counts["true_negative"],
                        "condition_precision": condition_metrics["condition_precision"],
                        "condition_recall": condition_metrics["condition_recall"],
                        "action_success_rate": accepted_accuracy,
                        "observations": sum(condition_counts.values()),
                    }
                )

        contexts_dir = self.run_dir / "contexts"
        contexts_dir.mkdir(parents=True, exist_ok=True)
        csv_path = contexts_dir / "context_metrics.csv"
        fieldnames = [
            "block_id",
            "nid",
            "accepted_accuracy",
            "accept_rate",
            "lcb_score",
            "condition_true_positive",
            "condition_false_positive",
            "condition_false_negative",
            "condition_true_negative",
            "condition_precision",
            "condition_recall",
            "action_success_rate",
            "observations",
        ]
        writer_buffer = io.StringIO()
        writer = csv.DictWriter(writer_buffer, fieldnames=fieldnames)
        writer.writeheader()
        for row in metrics:
            writer.writerow(row)
        _atomic_write_text(csv_path, writer_buffer.getvalue())
        self._save_visualization_artifacts()

    def _save_context_catalog(self, sampled_contexts: SampledContext | list[SampledContext] | None) -> None:
        if sampled_contexts is None:
            sampled_context_list: list[SampledContext] = []
        elif isinstance(sampled_contexts, list):
            sampled_context_list = list(sampled_contexts)
        else:
            sampled_context_list = [sampled_contexts]
        last_sampled_context_payload = (
            self._serialize_sampled_context(sampled_context_list[-1])
            if sampled_context_list
            else (self._recent_sampled_contexts[0] if self._recent_sampled_contexts else None)
        )
        payload = {
            "epoch": self.epoch,
            "last_sampled_context": last_sampled_context_payload,
            "epoch_sampled_contexts": [
                {
                    "batch": f"ctx{index + 1:03d}",
                    "context_id": sampled_context.context_id,
                    "selected_block_nodes": sampled_context.runtime_payload(),
                    "sampling_trace": list(sampled_context.sampling_trace),
                }
                for index, sampled_context in enumerate(sampled_context_list)
            ],
            "recent_sampled_contexts": list(self._recent_sampled_contexts),
            "recent_completed_cases": list(self._recent_completed_cases),
            "active_revision_jobs": list(self._active_revision_jobs.values()),
            "pending_revision_nodes": self._pending_revision_nodes(),
            "blocks": {
                str(block_id): {
                    "nodes": [
                        {
                            "nid": node.identifier,
                            "runs_history": dict(node.data.runs_history),
                            "lcb_score": float(node.data.lcb_score),
                            "accepted_accuracy": (
                                round(
                                    (node.data.runs_history.get("success", 0) or 0)
                                    / (node.data.runs_history.get("total", 0) or 1),
                                    4,
                                )
                                if (node.data.runs_history.get("total", 0) or 0)
                                else 0.0
                            ),
                            "accept_rate": (
                                round(
                                    (node.data.runs_history.get("total", 0) or 0)
                                    / (node.data.runs_history.get("screened_total", 0) or 1),
                                    4,
                                )
                                if (node.data.runs_history.get("screened_total", 0) or 0)
                                else 0.0
                            ),
                            "feedback_count": len(node.data.feedbacks),
                            "pending_feedback_count": self._new_feedback_count(node.data),
                            "pending_rejected_feedback_count": self._new_rejected_feedback_count(node.data),
                            "new_feedback_count": self._new_feedback_count(node.data),
                            "new_rejected_feedback_count": self._new_rejected_feedback_count(node.data),
                            "completed_feedback_cursor": self._completed_feedback_cursor(node.data),
                            "completed_rejected_feedback_cursor": self._completed_rejected_feedback_cursor(node.data),
                            "archived_feedback_count": len(node.data.feedback_archive),
                            "last_outcome": node.data.last_outcome,
                            "last_sample_id": node.data.last_sample_id,
                            "last_updated_at": node.data.last_updated_at,
                            "last_selected": node.data.last_selected,
                            "last_revision_status": node.data.last_revision_status,
                            "last_report_path": node.data.last_report_path,
                            "revision_history_count": self._revision_history_count(node.data),
                            "latest_revision_analysis_path": self._latest_revision_analysis_path(node.data),
                            "class_name": (
                                inspected.class_name
                                if (
                                    inspected := self._inspect_block_node(
                                        block_id=block_id,
                                        block_nid=node.identifier,
                                    )
                                )
                                is not None
                                else "(invalid)"
                            ),
                            "mechanism": (
                                inspected.mechanism
                                if inspected is not None
                                else _preview_text(node.data.current, limit=180)
                            ),
                        }
                        for node in block_tree.tree.all_nodes()
                    ]
                }
                for block_id, block_tree in enumerate(self.block_trees)
            },
        }
        path = self.run_dir / "context_catalog.json"
        _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))

    def _context_catalog_lookup(self) -> dict[str, dict[str, Any]]:
        path = self.run_dir / "context_catalog.json"
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

        lookup: dict[str, dict[str, Any]] = {}

        def _remember(item: Any) -> None:
            if not isinstance(item, dict):
                return
            context_id = str(item.get("context_id") or "").strip()
            if context_id:
                lookup[context_id] = item

        _remember(payload.get("last_sampled_context"))
        for section in ("epoch_sampled_contexts", "recent_sampled_contexts"):
            for item in payload.get(section) or []:
                _remember(item)
        return lookup

    def _build_revision_context_snapshot(
        self,
        *,
        block_id: int,
        block_nid: str,
        class_name: str,
        mechanism: str,
        feedback_objects: list[BlockCaseFeedback],
        auxiliary_feedback_objects: list[BlockCaseFeedback],
    ) -> dict[str, Any]:
        catalog_lookup = self._context_catalog_lookup()
        contexts: dict[str, dict[str, Any]] = {}
        selected_lookup: dict[tuple[int, str], dict[str, Any]] = {}

        def _compact_selected_node(selection: dict[str, Any]) -> dict[str, Any]:
            return {
                "block_id": selection.get("block_id"),
                "block_nid": selection.get("block_nid"),
                "class_name": selection.get("class_name"),
                "mechanism": selection.get("mechanism"),
            }

        def _compact_sampling_trace(trace_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            compacted: list[dict[str, Any]] = []
            for trace_item in list(trace_items or []):
                if not isinstance(trace_item, dict):
                    continue
                compacted.append(
                    {
                        "block_id": trace_item.get("block_id"),
                        "selected_nid": trace_item.get("selected_nid"),
                    }
                )
            return compacted

        for feedback in [*feedback_objects, *auxiliary_feedback_objects]:
            context_id = str(feedback.context_id or "").strip() or "unknown-context"
            entry = contexts.setdefault(
                context_id,
                {
                    "context_id": context_id,
                    "feedback_case_count": 0,
                    "sample_ids": [],
                    "selected_block_nodes": [],
                    "sampling_trace": [],
                },
            )
            entry["feedback_case_count"] += 1
            if feedback.sample_id and feedback.sample_id not in entry["sample_ids"]:
                entry["sample_ids"].append(feedback.sample_id)
            if feedback.selected_block_nodes and not entry["selected_block_nodes"]:
                entry["selected_block_nodes"] = [
                    _compact_selected_node(selection)
                    for selection in list(feedback.selected_block_nodes)
                    if isinstance(selection, dict)
                ]
            catalog_item = catalog_lookup.get(context_id) or {}
            if catalog_item.get("selected_block_nodes") and not entry["selected_block_nodes"]:
                entry["selected_block_nodes"] = [
                    _compact_selected_node(selection)
                    for selection in list(catalog_item.get("selected_block_nodes") or [])
                    if isinstance(selection, dict)
                ]
            if catalog_item.get("sampling_trace") and not entry["sampling_trace"]:
                entry["sampling_trace"] = _compact_sampling_trace(list(catalog_item.get("sampling_trace") or []))

            for selection in entry["selected_block_nodes"]:
                if not isinstance(selection, dict):
                    continue
                key = (
                    int(selection.get("block_id")) if selection.get("block_id") is not None else -1,
                    str(selection.get("block_nid") or ""),
                )
                if key not in selected_lookup:
                    selected_lookup[key] = dict(selection)

        context_items = sorted(contexts.values(), key=lambda item: str(item.get("context_id") or ""))
        sampling_trace_summary = [
            {
                "context_id": item["context_id"],
                "sampling_trace": list(item.get("sampling_trace") or []),
            }
            for item in context_items
        ]
        selected_block_nodes = list(selected_lookup.values())
        if not selected_block_nodes:
            selected_block_nodes = [
                {
                    "block_id": block_id,
                    "block_nid": block_nid,
                    "class_name": class_name,
                    "mechanism": mechanism,
                }
            ]

        return {
            "target": {
                "block_id": block_id,
                "block_nid": block_nid,
                "class_name": class_name,
                "mechanism": mechanism,
            },
            "context_count": len(context_items),
            "contexts": context_items,
            "selected_block_nodes": [_compact_selected_node(item) for item in selected_block_nodes],
            "sampling_trace_summary": sampling_trace_summary,
        }

    def _build_code_agent_revision_request(
        self,
        *,
        job_id: str,
        batch_label: str,
        artifact_stem: str,
        block_id: int,
        block_nid: str,
        class_name: str,
        mechanism: str,
        current_block_code: str,
        summary: BlockFeedbackSummary,
        feedback_objects: list[BlockCaseFeedback],
        auxiliary_feedback_objects: list[BlockCaseFeedback],
        epoch: int,
    ) -> CodeAgentRevisionRequest:
        context_snapshot = self._build_revision_context_snapshot(
            block_id=block_id,
            block_nid=block_nid,
            class_name=class_name,
            mechanism=mechanism,
            feedback_objects=feedback_objects,
            auxiliary_feedback_objects=auxiliary_feedback_objects,
        )
        return CodeAgentRevisionRequest(
            job_id=job_id,
            run_id=self.run_dir.name,
            epoch=epoch,
            batch_label=batch_label,
            artifact_stem=artifact_stem,
            run_dir=self.run_dir,
            block_id=block_id,
            block_nid=block_nid,
            class_name=class_name,
            mechanism=mechanism,
            current_block_code=current_block_code,
            summary_payload=_compact_revision_summary_payload(summary),
            context_snapshot=context_snapshot,
            feedback_batch=[asdict(item) for item in feedback_objects],
            revision_lineage_payload=self._build_revision_lineage_payload(
                block_id=block_id,
                block_nid=block_nid,
                class_name=class_name,
                mechanism=mechanism,
            ),
            history_summary_payload=self._build_revision_history_summary_payload(
                block_id=block_id,
                block_nid=block_nid,
                class_name=class_name,
                mechanism=mechanism,
                epoch=epoch,
            ),
            auxiliary_rejected_feedbacks=[asdict(item) for item in auxiliary_feedback_objects],
        )

    @staticmethod
    def _revision_attempt_label(repair_attempt: int) -> str:
        if repair_attempt <= 0:
            return "initial"
        return f"repair{repair_attempt:02d}"

    @staticmethod
    def _append_post_revision_check_summary(
        *,
        analysis_path: Path,
        postcheck_payload: dict[str, Any],
    ) -> None:
        if not analysis_path.exists():
            return
        text = _read_text_if_exists(analysis_path)
        if not text.strip():
            return

        begin_marker = "<!-- KnowEvo:backend-post-revision-check:start -->"
        end_marker = "<!-- KnowEvo:backend-post-revision-check:end -->"
        self_check = postcheck_payload.get("self_check")
        if not isinstance(self_check, dict):
            self_check = {}
        issues = _post_revision_check_issues(postcheck_payload)
        issue_text = "none" if not issues else "; ".join(str(item) for item in issues)
        attempt_label = str(postcheck_payload.get("attempt_label") or "").strip() or "unknown"
        source_origin = str(postcheck_payload.get("candidate_source_origin") or "").strip() or "unknown"

        section = "\n".join(
            [
                begin_marker,
                "## Backend Post-Revision Check",
                "",
                f"- attempt: {attempt_label}",
                f"- ok: {'true' if bool(postcheck_payload.get('ok')) else 'false'}",
                f"- self_check.ok: {'true' if bool(self_check.get('ok')) else 'false'}",
                f"- self_check.returncode: {self_check.get('returncode')}",
                f"- issues: {issue_text}",
                f"- candidate_source_origin: {source_origin}",
                "- postcheck artifact: `output/post_revision_check.json`",
                end_marker,
            ]
        )

        if begin_marker in text and end_marker in text:
            prefix, remainder = text.split(begin_marker, 1)
            _, suffix = remainder.split(end_marker, 1)
            updated = prefix.rstrip() + "\n\n" + section + suffix
        else:
            updated = text.rstrip() + "\n\n" + section + "\n"
        _atomic_write_text(analysis_path, updated)

    def _build_revision_repair_prompt(
        self,
        *,
        block_id: int,
        block_nid: str,
        class_name: str,
        repair_attempt: int,
        postcheck_payload: dict[str, Any],
    ) -> str:
        issues = _post_revision_check_issues(postcheck_payload)
        issue_lines = [f"- {item}" for item in issues] or ["- unknown post-revision check failure"]
        has_syntax_issue = _has_python_syntax_issue(issues)
        syntax_error_detail = _extract_syntax_error_detail(issues) if has_syntax_issue else ""

        lines = [
            f"The current `output/revised_block.py` for block {block_id}:{block_nid} ({class_name}) failed post-revision checks.",
            "",
            f"Repair attempt: {repair_attempt}",
            "",
            "If the `Skill` tool is available, invoke it for `KnowEvo-block-revision` before substantive work.",
            "Read `.KnowEvo/skills/KnowEvo-block-revision/SKILL.md` directly from the workspace so the scientific workflow still applies even if the tool is skipped.",
            "Read `TASK.md` first to recover the original scientific objective, evidence layout, and output contract.",
            "Read these files before editing:",
            "- `.KnowEvo/skills/KnowEvo-block-revision/SKILL.md`",
            "- `TASK.md`",
            "- `output/revised_block.py`",
            "- `output/revision_analysis.md`",
            "- `output/post_revision_check.json`",
            "- `output/self_check_result.json`",
            "- `src/runtime_contract.py`",
            "- `src/self_check_revision.py`",
            "- `evidence/revision_packet.json`",
            "- `evidence/representative_cases.json`",
            "- `evidence/summary.json`",
            "- `evidence/history_summary.json`",
            "- `evidence/diagnostics.json`",
            "- `evidence/case_index.json`",
            "",
            "Concrete failures:",
            *issue_lines,
        ]

        if has_syntax_issue:
            lines += [
                "",
                "## Syntax / Indentation Error — PRIORITY FIX",
                "The file `output/revised_block.py` contains a Python syntax error.",
                f"Error detail: {syntax_error_detail}" if syntax_error_detail else "",
                "",
                "Steps to diagnose and fix the syntax error:",
                "1. Run: `python -c \"import ast; ast.parse(open('output/revised_block.py').read())\"` to confirm the error.",
                "2. Open `output/revised_block.py` and fix the Python syntax error at the reported line.",
                "   Common causes: unterminated string literal (file was truncated), incorrect indentation,",
                "   unmatched parentheses/brackets, or a bare `pass`/`...` where a real body is needed.",
                "3. After editing, re-run the same `python -c` command to confirm the syntax error is gone.",
                "4. Only continue to the next steps once the file parses cleanly.",
            ]
            lines = [ln for ln in lines if ln != ""]

        lines += [
            "",
            "Required actions:",
            "- fix only the concrete issues listed above while preserving the class name and runtime contract",
            "- if `output/revised_block.py` is empty, truncated, or still broken, rewrite the whole class from scratch in that file",
            "- if `output/revision_analysis.md` is empty, recreate it with a concise evidence-grounded repair note",
            "- if the prior analysis drifted into unsupported claims, replace it with a task-grounded diagnosis using the local evidence files above",
            "- re-check the helpful vs harmful cohort patterns before editing if the failure suggests the previous diagnosis was shallow or unsupported",
            "- overwrite `output/revised_block.py` with the repaired class",
        ]

        if has_syntax_issue:
            lines.append(
                "- VERIFY SYNTAX: run `python -c \"import ast; ast.parse(open('output/revised_block.py').read())\"` and confirm no error before continuing"
            )

        lines += [
            "- re-run `python src/self_check_revision.py` and ensure it passes",
            "- append a short repair note to `output/revision_analysis.md` describing the bug and the fix",
            "",
            "Do not reduce the repair to contract cleanup alone when the evidence shows the heuristic itself still needs correction.",
            "For sequence-only tasks, do not make structural claims unless the workspace contains explicit structural evidence that you actually inspected.",
            "Do not stop after explaining the bug. Leave the repaired code in `output/revised_block.py`.",
        ]

        return "\n".join(lines)

    def _append_local_postcheck_repair_note(
        self,
        *,
        analysis_path: Path,
        repair_attempt: int,
        issues: list[str],
        applied_fixes: list[str],
    ) -> None:
        existing = _read_text_if_exists(analysis_path).rstrip()
        marker = "## Local Post-Check Repair"
        note_lines = [
            marker,
            "",
            f"- repair attempt: {self._revision_attempt_label(repair_attempt)}",
            "- trigger issues: " + "; ".join(issues) if issues else "- trigger issues: unknown",
        ]
        note_lines.extend(f"- applied fix: {item}" for item in applied_fixes)
        note_text = "\n".join(note_lines).strip()
        if marker in existing:
            updated = re.sub(
                rf"{re.escape(marker)}[\s\S]*$",
                note_text,
                existing,
                count=1,
            ).rstrip()
        else:
            updated = "\n\n".join(part for part in (existing, note_text) if part).rstrip()
        _atomic_write_text(analysis_path, updated + "\n")

    async def _attempt_local_postcheck_repair(
        self,
        *,
        prepared: PreparedCodeAgentRevision,
        revision_result: CodeAgentRevisionResult,
        postcheck_payload: dict[str, Any],
        block_id: int,
        block_nid: str,
        expected_class_name: str,
        artifact_stem: str,
        repair_attempt: int,
    ) -> tuple[SelectedBlockNode | None, dict[str, Any], list[str]]:
        issues = _post_revision_check_issues(postcheck_payload)
        current_source = _read_text_if_exists(prepared.paths.output_file)

        if _has_python_syntax_issue(issues):
            syntax_repaired_source, syntax_fixes = _local_truncation_syntax_repair(current_source)
            if syntax_repaired_source and syntax_fixes:
                _atomic_write_text(prepared.paths.output_file, syntax_repaired_source)
                self._append_local_postcheck_repair_note(
                    analysis_path=prepared.paths.analysis_output_path,
                    repair_attempt=repair_attempt,
                    issues=issues,
                    applied_fixes=syntax_fixes,
                )
                self._save_log(
                    self.run_dir / "code_agent" / f"{artifact_stem}.{self._revision_attempt_label(repair_attempt)}.local_syntax_repair.py",
                    syntax_repaired_source,
                )
                logger.info(
                    "Local syntax repair applied for block %s:%s: %s",
                    block_id,
                    block_nid,
                    "; ".join(syntax_fixes),
                )
                current_source = syntax_repaired_source

                candidate, repaired_payload = await self._postcheck_revision_candidate(
                    prepared=prepared,
                    revision_result=revision_result,
                    block_id=block_id,
                    block_nid=block_nid,
                    expected_class_name=expected_class_name,
                    artifact_stem=artifact_stem,
                    repair_attempt=repair_attempt,
                )
                repaired_payload = dict(repaired_payload)
                repaired_payload["local_postcheck_repair"] = {
                    "applied_fixes": list(syntax_fixes),
                    "trigger_issues": list(issues),
                }
                postcheck_path = prepared.paths.output_file.parent / "post_revision_check.json"
                write_workspace_json(postcheck_path, repaired_payload, postcheck_path.parent.parent)
                self._save_log(
                    self.run_dir / "code_agent" / f"{artifact_stem}.{self._revision_attempt_label(repair_attempt)}.local_syntax_repair.postcheck.json",
                    json.dumps(repaired_payload, ensure_ascii=False, indent=2),
                )
                if candidate is not None:
                    return candidate, repaired_payload, syntax_fixes
                postcheck_payload = repaired_payload
                issues = _post_revision_check_issues(repaired_payload)

        repaired_source, applied_fixes = _repair_revised_block_trajectory_payloads(
            current_source,
            issues=issues,
        )
        if not repaired_source or not applied_fixes:
            return None, postcheck_payload, []

        attempt_label = self._revision_attempt_label(repair_attempt)
        _atomic_write_text(prepared.paths.output_file, repaired_source)
        self._append_local_postcheck_repair_note(
            analysis_path=prepared.paths.analysis_output_path,
            repair_attempt=repair_attempt,
            issues=issues,
            applied_fixes=applied_fixes,
        )
        self._save_log(
            self.run_dir / "code_agent" / f"{artifact_stem}.{attempt_label}.local_repair.py",
            repaired_source,
        )

        candidate, repaired_payload = await self._postcheck_revision_candidate(
            prepared=prepared,
            revision_result=revision_result,
            block_id=block_id,
            block_nid=block_nid,
            expected_class_name=expected_class_name,
            artifact_stem=artifact_stem,
            repair_attempt=repair_attempt,
        )
        repaired_payload = dict(repaired_payload)
        repaired_payload["local_postcheck_repair"] = {
            "applied_fixes": list(applied_fixes),
            "trigger_issues": list(issues),
        }
        postcheck_path = prepared.paths.output_file.parent / "post_revision_check.json"
        write_workspace_json(postcheck_path, repaired_payload, postcheck_path.parent.parent)
        self._save_log(
            self.run_dir / "code_agent" / f"{artifact_stem}.{attempt_label}.local_repair.postcheck.json",
            json.dumps(repaired_payload, ensure_ascii=False, indent=2),
        )
        return candidate, repaired_payload, applied_fixes

    async def _postcheck_revision_candidate(
        self,
        *,
        prepared: PreparedCodeAgentRevision,
        revision_result: CodeAgentRevisionResult,
        block_id: int,
        block_nid: str,
        expected_class_name: str,
        artifact_stem: str,
        repair_attempt: int,
    ) -> tuple[SelectedBlockNode | None, dict[str, Any]]:
        candidate: SelectedBlockNode | None = None
        normalize_error: str | None = None
        code_text = _read_text_if_exists(prepared.paths.output_file)
        analysis_text = _read_text_if_exists(prepared.paths.analysis_output_path)
        response_text = str(revision_result.response_text or "").strip()
        response_code = (extract_last_code_block(response_text) or response_text).strip()
        candidate_source_origin = ""
        normalize_errors: list[str] = []
        candidate_sources: list[tuple[str, str]] = []
        candidate_block_nid = (
            f"{block_nid}__candidate"
            if not artifact_stem
            else f"{block_nid}__candidate_{artifact_stem}"
        )

        if code_text.strip():
            candidate_sources.append(("output_file", code_text))
        if response_code and response_code != code_text.strip():
            candidate_sources.append(("response_text", response_code))

        if not candidate_sources:
            normalize_error = "No Python code found in output/revised_block.py or response.md"
        else:
            for source_origin, source_text in candidate_sources:
                try:
                    candidate = _normalize_revised_block_code(
                        source_text,
                        block_id=block_id,
                        block_nid=candidate_block_nid,
                        expected_class_name=expected_class_name,
                    )
                    candidate_source_origin = source_origin
                    if source_origin != "output_file":
                        _atomic_write_text(prepared.paths.output_file, candidate.source)
                        code_text = candidate.source
                    break
                except Exception as exc:
                    normalize_errors.append(f"{source_origin}: {exc}")
            if candidate is None and normalize_errors:
                normalize_error = "; ".join(_dedupe_nonempty_strings(normalize_errors))

        self_check = await self.revision_backend.run_workspace_self_check(paths=prepared.paths)
        code_text = _read_text_if_exists(prepared.paths.output_file)
        analysis_text = _read_text_if_exists(prepared.paths.analysis_output_path)
        payload = _build_post_revision_check_payload(
            repair_attempt=repair_attempt,
            block_id=block_id,
            block_nid=block_nid,
            expected_class_name=expected_class_name,
            response_path=revision_result.response_path,
            analysis_path=revision_result.analysis_file,
            workspace_path=revision_result.workspace_path,
            output_file=revision_result.output_file,
            self_check=self_check,
            normalize_error=normalize_error,
            candidate=candidate,
            revised_block_present=bool(code_text.strip()),
            analysis_present=bool(analysis_text.strip()),
            response_present=bool(response_text),
            revision_status=revision_result.status,
            candidate_source_origin=candidate_source_origin or None,
        )
        postcheck_path = prepared.paths.output_file.parent / "post_revision_check.json"
        write_workspace_json(postcheck_path, payload, postcheck_path.parent.parent)
        self._append_post_revision_check_summary(
            analysis_path=prepared.paths.analysis_output_path,
            postcheck_payload=payload,
        )
        self._save_log(
            self.run_dir / "code_agent" / f"{artifact_stem}.{self._revision_attempt_label(repair_attempt)}.postcheck.json",
            json.dumps(payload, ensure_ascii=False, indent=2),
        )
        if not payload["ok"]:
            candidate = None
        return candidate, payload

    async def _revise_block_with_code_agent(
        self,
        *,
        job_id: str,
        batch_label: str,
        block_id: int,
        block_nid: str,
        feedback_batch: list[dict[str, Any]],
        auxiliary_rejected_feedbacks: list[dict[str, Any]] | None = None,
        epoch: int,
        artifact_suffix: str | None = None,
    ) -> tuple[SelectedBlockNode | None, BlockFeedbackSummary | None]:
        current_block = inspect_strategy_block_source(
            self.block_trees[block_id].content(block_nid),
            block_id=block_id,
            block_nid=block_nid,
            source_label=f"<block-{block_id}-{block_nid}>",
        )
        feedback_objects = [BlockCaseFeedback(**item) for item in feedback_batch]
        auxiliary_feedback_objects = [
            BlockCaseFeedback(**item) for item in (auxiliary_rejected_feedbacks or [])
        ]
        summary = summarize_block_feedbacks(
            block_id=block_id,
            block_nid=block_nid,
            epoch=epoch,
            phase="train",
            feedbacks=feedback_objects,
        )
        artifact_stem = self._artifact_stem(
            f"block_{block_id}.{block_nid}.e{epoch:03d}",
            suffix=artifact_suffix,
        )
        logger.info(
            "Revising block %s:%s class=%s revision=%s with %s feedbacks and %s auxiliary screening rejections accepted_accuracy=%.2f accept_rate=%.2f mean_score_delta=%s no_mutation=%s collision=%s error=%s",
            block_id,
            block_nid,
            current_block.class_name,
            artifact_suffix or "batch001",
            len(feedback_objects),
            len(auxiliary_feedback_objects),
            summary.accepted_accuracy,
            summary.accept_rate,
            summary.mean_score_delta,
            summary.no_mutation_cases,
            summary.collision_cases,
            summary.error_cases,
        )
        logger.info(
            "Current capability for block %s:%s: %s",
            block_id,
            block_nid,
            _preview_text(current_block.mechanism, limit=220),
        )
        request = self._build_code_agent_revision_request(
            job_id=job_id,
            batch_label=batch_label,
            artifact_stem=artifact_stem,
            block_id=block_id,
            block_nid=block_nid,
            class_name=current_block.class_name,
            mechanism=current_block.mechanism,
            current_block_code=current_block.source,
            summary=summary,
            feedback_objects=feedback_objects,
            auxiliary_feedback_objects=auxiliary_feedback_objects,
            epoch=epoch,
        )
        job_paths = self.revision_backend.job_paths(run_dir=self.run_dir, job_id=job_id)
        if job_id in self._active_revision_jobs:
            self._active_revision_jobs[job_id].update(
                {
                    "workspace_path": str(job_paths.workspace_dir),
                    "session_meta_path": str(job_paths.session_meta_path),
                    "workspace_status_path": str(job_paths.workspace_status_path),
                    "response_live_path": str(job_paths.response_live_path),
                    "progress_log_path": str(job_paths.progress_log_path),
                    "stderr_path": str(job_paths.stderr_log_path),
                    "history_summary_path": str(job_paths.history_summary_path),
                    "self_check_result_path": str(job_paths.output_file.parent / "self_check_result.json"),
                    "post_revision_check_path": str(job_paths.output_file.parent / "post_revision_check.json"),
                    "context_summary": list(request.context_snapshot.get("contexts") or []),
                    "selected_block_nodes": list(request.context_snapshot.get("selected_block_nodes") or []),
                }
            )
        self.revision_backend.write_session_meta(
            request=request,
            paths=job_paths,
            status="queued",
        )
        prepared = self.revision_backend.prepare_revision(request)
        initial_prompt_text = prepared.paths.prompt_log_path.read_text(encoding="utf-8")
        self._save_log(
            self.run_dir / "code_agent" / f"{artifact_stem}.prompt.md",
            initial_prompt_text,
        )
        self._save_log(
            self.run_dir / "code_agent" / f"{artifact_stem}.initial.prompt.md",
            initial_prompt_text,
        )

        current_prepared = prepared
        for repair_attempt in range(self.max_revision_postcheck_repairs + 1):
            attempt_label = self._revision_attempt_label(repair_attempt)
            if repair_attempt > 0:
                self._save_log(
                    self.run_dir / "code_agent" / f"{artifact_stem}.{attempt_label}.prompt.md",
                    current_prepared.prompt_text,
                )
            try:
                revision_result = await self.revision_backend.revise(current_prepared)
            except Exception as exc:
                fallback_code = _read_text_if_exists(job_paths.output_file)
                fallback_analysis = _read_text_if_exists(job_paths.analysis_output_path)
                fallback_response = _read_text_if_exists(job_paths.response_log_path)
                revision_result = CodeAgentRevisionResult(
                    job_id=job_id,
                    runner=str(getattr(current_prepared.config, "backend", "subprocess") or "subprocess"),
                    command=list(getattr(current_prepared.config, "command", ()) or ()),
                    status="failed",
                    response_text=fallback_response,
                    revised_code=fallback_code,
                    workspace_path=str(job_paths.workspace_dir),
                    output_file=str(job_paths.output_file),
                    prompt_path=str(job_paths.prompt_log_path),
                    response_path=str(job_paths.response_log_path),
                    session_meta_path=str(job_paths.session_meta_path),
                    analysis_file=str(job_paths.analysis_output_path),
                    process_id=None,
                )
                postcheck_payload: dict[str, Any] | None = None
                if fallback_code.strip() or fallback_response.strip():
                    candidate, postcheck_payload = await self._postcheck_revision_candidate(
                        prepared=current_prepared,
                        revision_result=revision_result,
                        block_id=block_id,
                        block_nid=block_nid,
                        expected_class_name=current_block.class_name,
                        artifact_stem=artifact_stem,
                        repair_attempt=repair_attempt,
                    )
                    if candidate is not None:
                        if job_id in self._active_revision_jobs:
                            self._active_revision_jobs[job_id].update(
                                {
                                    "status": "completed",
                                    "updated_at": _utc_now_str(),
                                    "repair_attempt": repair_attempt,
                                    "postcheck_ok": True,
                                    "postcheck_issues": [],
                                    "postcheck_attempt_label": attempt_label,
                                }
                            )
                        self.revision_backend.write_session_meta(
                            request=current_prepared.request,
                            paths=current_prepared.paths,
                            status="completed",
                            extra={
                                "repair_attempt": repair_attempt,
                                "postcheck_ok": True,
                                "postcheck_issues": [],
                                "postcheck_attempt_label": attempt_label,
                                "candidate_source_origin": postcheck_payload.get("candidate_source_origin"),
                                "recovered_after_backend_error": True,
                                "last_backend_error": f"{type(exc).__name__}: {exc}",
                            },
                        )
                        logger.warning(
                            "Code agent revision backend failed for block %s:%s but recoverable outputs passed post-checks: %s: %s",
                            block_id,
                            block_nid,
                            type(exc).__name__,
                            exc,
                        )
                        return candidate, summary
                    candidate, postcheck_payload, local_repair_fixes = await self._attempt_local_postcheck_repair(
                        prepared=current_prepared,
                        revision_result=revision_result,
                        postcheck_payload=postcheck_payload,
                        block_id=block_id,
                        block_nid=block_nid,
                        expected_class_name=current_block.class_name,
                        artifact_stem=artifact_stem,
                        repair_attempt=repair_attempt,
                    )
                    if candidate is not None:
                        if job_id in self._active_revision_jobs:
                            self._active_revision_jobs[job_id].update(
                                {
                                    "status": "completed",
                                    "updated_at": _utc_now_str(),
                                    "repair_attempt": repair_attempt,
                                    "postcheck_ok": True,
                                    "postcheck_issues": [],
                                    "postcheck_attempt_label": attempt_label,
                                    "local_postcheck_repair": list(local_repair_fixes),
                                }
                            )
                        self.revision_backend.write_session_meta(
                            request=current_prepared.request,
                            paths=current_prepared.paths,
                            status="completed",
                            extra={
                                "repair_attempt": repair_attempt,
                                "postcheck_ok": True,
                                "postcheck_issues": [],
                                "postcheck_attempt_label": attempt_label,
                                "candidate_source_origin": postcheck_payload.get("candidate_source_origin"),
                                "recovered_after_backend_error": True,
                                "last_backend_error": f"{type(exc).__name__}: {exc}",
                                "local_postcheck_repair": list(local_repair_fixes),
                            },
                        )
                        logger.warning(
                            "Code agent revision backend failed for block %s:%s but deterministic local post-check repair recovered the candidate: %s: %s",
                            block_id,
                            block_nid,
                            type(exc).__name__,
                            exc,
                        )
                        return candidate, summary
                if postcheck_payload is None:
                    postcheck_payload = _build_post_revision_check_payload(
                        repair_attempt=repair_attempt,
                        block_id=block_id,
                        block_nid=block_nid,
                        expected_class_name=current_block.class_name,
                        response_path=str(job_paths.response_log_path),
                        analysis_path=str(job_paths.analysis_output_path),
                        workspace_path=str(job_paths.workspace_dir),
                        output_file=str(job_paths.output_file),
                        self_check={
                            "ok": False,
                            "issues": [
                                "self-check was not run because the Code agent revision backend failed before a recoverable candidate was written"
                            ],
                        },
                        normalize_error=None,
                        candidate=None,
                        revised_block_present=bool(fallback_code.strip()),
                        analysis_present=bool(fallback_analysis.strip()),
                        response_present=bool(fallback_response.strip()),
                        revision_status="failed",
                        extra_issues=[f"backend: {type(exc).__name__}: {exc}"],
                    )
                else:
                    postcheck_payload = dict(postcheck_payload)
                    postcheck_payload["issues"] = _dedupe_nonempty_strings(
                        [*list(postcheck_payload.get("issues") or []), f"backend: {type(exc).__name__}: {exc}"]
                    )
                    postcheck_payload["ok"] = False
                postcheck_path = current_prepared.paths.output_file.parent / "post_revision_check.json"
                write_workspace_json(postcheck_path, postcheck_payload, postcheck_path.parent.parent)
                self._save_log(
                    self.run_dir / "code_agent" / f"{artifact_stem}.{attempt_label}.postcheck.json",
                    json.dumps(postcheck_payload, ensure_ascii=False, indent=2),
                )

                issues = list(postcheck_payload.get("issues") or [])
                if job_id in self._active_revision_jobs:
                    self._active_revision_jobs[job_id].update(
                        {
                            "postcheck_ok": bool(postcheck_payload.get("ok")),
                            "postcheck_issues": issues,
                            "postcheck_attempt_label": attempt_label,
                            "repair_attempt": repair_attempt,
                        }
                    )
                if repair_attempt >= self.max_revision_postcheck_repairs:
                    logger.exception(
                        "Code agent revision backend failed for block %s:%s after %s attempts: %s",
                        block_id,
                        block_nid,
                        repair_attempt + 1,
                        exc,
                    )
                    raise

                next_attempt = repair_attempt + 1
                logger.warning(
                    "Code agent revision backend failed for block %s:%s on %s; requesting repair attempt %s. Issues: %s",
                    block_id,
                    block_nid,
                    attempt_label,
                    next_attempt,
                    "; ".join(issues) if issues else f"{type(exc).__name__}: {exc}",
                )
                if job_id in self._active_revision_jobs:
                    self._active_revision_jobs[job_id].update(
                        {
                            "status": "repairing",
                            "updated_at": _utc_now_str(),
                            "repair_attempt": next_attempt,
                        }
                    )
                self.revision_backend.write_session_meta(
                    request=prepared.request,
                    paths=prepared.paths,
                    status="repairing",
                    extra={
                        "repair_attempt": next_attempt,
                        "repair_issues": issues,
                        "last_attempt_label": attempt_label,
                        "last_backend_error": f"{type(exc).__name__}: {exc}",
                    },
                )
                repair_prompt = self._build_revision_repair_prompt(
                    block_id=block_id,
                    block_nid=block_nid,
                    class_name=current_block.class_name,
                    repair_attempt=next_attempt,
                    postcheck_payload=postcheck_payload,
                )
                current_prepared = PreparedCodeAgentRevision(
                    config=prepared.config,
                    request=prepared.request,
                    paths=prepared.paths,
                    prompt_text=repair_prompt,
                    system_prompt=prepared.system_prompt,
                )
                continue
            self._save_log(
                self.run_dir / "code_agent" / f"{artifact_stem}.response.md",
                revision_result.response_text,
            )
            self._save_log(
                self.run_dir / "code_agent" / f"{artifact_stem}.messages.json",
                json.dumps(revision_result.debug_payload(), ensure_ascii=False, indent=2),
            )
            self._save_log(
                self.run_dir / "code_agent" / f"{artifact_stem}.{attempt_label}.response.md",
                revision_result.response_text,
            )
            self._save_log(
                self.run_dir / "code_agent" / f"{artifact_stem}.{attempt_label}.messages.json",
                json.dumps(revision_result.debug_payload(), ensure_ascii=False, indent=2),
            )
            if job_id in self._active_revision_jobs:
                self._active_revision_jobs[job_id].update(
                    {
                        "revision_runner": revision_result.runner,
                        "process_id": revision_result.process_id,
                        "output_file": revision_result.output_file,
                        "repair_attempt": repair_attempt,
                    }
                )

            candidate, postcheck_payload = await self._postcheck_revision_candidate(
                prepared=current_prepared,
                revision_result=revision_result,
                block_id=block_id,
                block_nid=block_nid,
                expected_class_name=current_block.class_name,
                artifact_stem=artifact_stem,
                repair_attempt=repair_attempt,
            )
            if job_id in self._active_revision_jobs:
                self._active_revision_jobs[job_id].update(
                    {
                        "postcheck_ok": bool(postcheck_payload.get("ok")),
                        "postcheck_issues": list(postcheck_payload.get("issues") or []),
                        "postcheck_attempt_label": attempt_label,
                    }
                )
            if candidate is not None:
                if job_id in self._active_revision_jobs:
                    self._active_revision_jobs[job_id].update(
                        {
                            "status": "completed",
                            "updated_at": _utc_now_str(),
                            "repair_attempt": repair_attempt,
                            "postcheck_ok": True,
                            "postcheck_issues": [],
                            "postcheck_attempt_label": attempt_label,
                        }
                    )
                self.revision_backend.write_session_meta(
                    request=current_prepared.request,
                    paths=current_prepared.paths,
                    status="completed",
                    extra={
                        "repair_attempt": repair_attempt,
                        "postcheck_ok": True,
                        "postcheck_issues": [],
                        "postcheck_attempt_label": attempt_label,
                        "candidate_source_origin": postcheck_payload.get("candidate_source_origin"),
                    },
                )
                logger.info(
                    "Code agent revision proposed candidate for block %s:%s class=%s mechanism=%s",
                    block_id,
                    block_nid,
                    candidate.class_name,
                    _preview_text(candidate.mechanism, limit=220),
                )
                if repair_attempt > 0:
                    logger.info(
                        "Code agent revision post-check repair succeeded for block %s:%s after %s repair attempts",
                        block_id,
                        block_nid,
                        repair_attempt,
                    )
                return candidate, summary

            candidate, postcheck_payload, local_repair_fixes = await self._attempt_local_postcheck_repair(
                prepared=current_prepared,
                revision_result=revision_result,
                postcheck_payload=postcheck_payload,
                block_id=block_id,
                block_nid=block_nid,
                expected_class_name=current_block.class_name,
                artifact_stem=artifact_stem,
                repair_attempt=repair_attempt,
            )
            if local_repair_fixes and job_id in self._active_revision_jobs:
                self._active_revision_jobs[job_id].update(
                    {
                        "local_postcheck_repair": list(local_repair_fixes),
                        "postcheck_ok": bool(postcheck_payload.get("ok")),
                        "postcheck_issues": list(postcheck_payload.get("issues") or []),
                    }
                )
            if candidate is not None:
                if job_id in self._active_revision_jobs:
                    self._active_revision_jobs[job_id].update(
                        {
                            "status": "completed",
                            "updated_at": _utc_now_str(),
                            "repair_attempt": repair_attempt,
                            "postcheck_ok": True,
                            "postcheck_issues": [],
                            "postcheck_attempt_label": attempt_label,
                            "local_postcheck_repair": list(local_repair_fixes),
                        }
                    )
                self.revision_backend.write_session_meta(
                    request=current_prepared.request,
                    paths=current_prepared.paths,
                    status="completed",
                    extra={
                        "repair_attempt": repair_attempt,
                        "postcheck_ok": True,
                        "postcheck_issues": [],
                        "postcheck_attempt_label": attempt_label,
                        "candidate_source_origin": postcheck_payload.get("candidate_source_origin"),
                        "local_postcheck_repair": list(local_repair_fixes),
                    },
                )
                logger.info(
                    "Code agent revision local post-check repair succeeded for block %s:%s after %s model attempts",
                    block_id,
                    block_nid,
                    repair_attempt + 1,
                )
                return candidate, summary

            issues = list(postcheck_payload.get("issues") or [])
            if repair_attempt >= self.max_revision_postcheck_repairs:
                if job_id in self._active_revision_jobs:
                    self._active_revision_jobs[job_id].update(
                        {
                            "status": "invalid",
                            "updated_at": _utc_now_str(),
                            "repair_attempt": repair_attempt,
                            "postcheck_ok": False,
                            "postcheck_issues": issues,
                            "postcheck_attempt_label": attempt_label,
                        }
                    )
                self.revision_backend.write_session_meta(
                    request=current_prepared.request,
                    paths=current_prepared.paths,
                    status="invalid",
                    extra={
                        "repair_attempt": repair_attempt,
                        "postcheck_ok": False,
                        "postcheck_issues": issues,
                        "postcheck_attempt_label": attempt_label,
                    },
                )
                logger.error(
                    "Invalid Code agent revision block for block %s:%s after post-checks: %s",
                    block_id,
                    block_nid,
                    "; ".join(issues) if issues else "unknown post-check failure",
                )
                return None, summary

            next_attempt = repair_attempt + 1
            logger.warning(
                "Code agent revision post-check failed for block %s:%s on %s; requesting repair attempt %s. Issues: %s",
                block_id,
                block_nid,
                attempt_label,
                next_attempt,
                "; ".join(issues) if issues else "unknown post-check failure",
            )
            if job_id in self._active_revision_jobs:
                self._active_revision_jobs[job_id].update(
                    {
                        "status": "repairing",
                        "updated_at": _utc_now_str(),
                        "repair_attempt": next_attempt,
                    }
                )
            self.revision_backend.write_session_meta(
                request=prepared.request,
                paths=prepared.paths,
                status="repairing",
                extra={
                    "repair_attempt": next_attempt,
                    "repair_issues": issues,
                    "last_attempt_label": attempt_label,
                },
            )
            repair_prompt = self._build_revision_repair_prompt(
                block_id=block_id,
                block_nid=block_nid,
                class_name=current_block.class_name,
                repair_attempt=next_attempt,
                postcheck_payload=postcheck_payload,
            )
            current_prepared = PreparedCodeAgentRevision(
                config=prepared.config,
                request=prepared.request,
                paths=prepared.paths,
                prompt_text=repair_prompt,
                system_prompt=prepared.system_prompt,
            )

        return None, summary

    def _build_revision_jobs(
        self,
        *,
        epoch: int,
        ready_nodes: list[tuple[int, str]] | None = None,
        max_jobs: int | None = None,
    ) -> list[RevisionJob]:
        jobs: list[RevisionJob] = []
        ready_nodes = ready_nodes or self._ready_block_nodes()
        if not ready_nodes:
            return jobs

        queued_or_running_jobs = self._queued_or_running_revision_jobs_by_node()
        for block_id, block_nid in ready_nodes:
            if max_jobs is not None and len(jobs) >= max_jobs:
                break
            if self._node_has_active_revision_job(
                block_id=block_id,
                block_nid=block_nid,
                queued_or_running_jobs=queued_or_running_jobs,
            ):
                continue

            node_data = self.block_trees[block_id].data(block_nid)
            feedback_cursor_start = self._completed_feedback_cursor(node_data)
            rejected_feedback_cursor_start = self._completed_rejected_feedback_cursor(node_data)
            feedback_batch = self._new_feedback_records(node_data)
            if len(feedback_batch) < self.block_feedback_threshold:
                continue

            auxiliary_rejected_feedbacks = self._new_rejected_feedback_records(node_data)
            batch_index = self._next_revision_batch_index(
                epoch=epoch,
                block_id=block_id,
                block_nid=block_nid,
            )
            jobs.append(
                RevisionJob(
                    block_id=block_id,
                    block_nid=block_nid,
                    epoch=epoch,
                    batch_index=batch_index,
                    feedback_batch=feedback_batch,
                    auxiliary_rejected_feedbacks=auxiliary_rejected_feedbacks,
                    feedback_cursor_start=feedback_cursor_start,
                    feedback_cursor_end=len(getattr(node_data, "feedbacks", []) or []),
                    rejected_feedback_cursor_start=rejected_feedback_cursor_start,
                    rejected_feedback_cursor_end=len(getattr(node_data, "rejected_feedbacks", []) or []),
                )
            )
            node_data.last_revision_status = "queued"
            logger.info(
                "Queued append-only revision job for block %s:%s using %s new accepted feedbacks and %s new rejected feedbacks; evidence retained on node",
                block_id,
                block_nid,
                len(feedback_batch),
                len(auxiliary_rejected_feedbacks),
            )

        return jobs

    def _effective_forward_submission_limit(self) -> int:
        return self.max_inflight_case_executions

    async def _run_revision_job(self, job: RevisionJob) -> RevisionOutcome:
        revision_backend = str(self.revision_backend.load_config().backend or "").strip()
        candidate, train_summary = await self._revise_block_with_code_agent(
            job_id=f"{job.block_id}:{job.block_nid}:e{job.epoch:03d}:{job.batch_label}",
            batch_label=job.batch_label,
            block_id=job.block_id,
            block_nid=job.block_nid,
            feedback_batch=job.feedback_batch,
            auxiliary_rejected_feedbacks=job.auxiliary_rejected_feedbacks,
            epoch=job.epoch,
            artifact_suffix=job.artifact_suffix,
        )
        if train_summary is not None:
            self._save_feedback_summary(train_summary, suffix=job.artifact_suffix)
        if candidate is None:
            return RevisionOutcome(
                job=job,
                candidate=None,
                train_summary=train_summary,
                revision_backend=revision_backend,
            )
        return RevisionOutcome(
            job=job,
            candidate=candidate,
            train_summary=train_summary,
            revision_backend=revision_backend,
        )

    def _print_revision_summary(
        self,
        outcome: RevisionOutcome,
        *,
        new_nid: str | None = None,
    ) -> None:
        job = outcome.job
        train_summary = outcome.train_summary

        lines = [
            f"## Epoch {job.epoch:03d} Revision Summary",
            f"- block: `{job.block_id}:{job.block_nid}`",
            f"- batch: `{job.batch_label}`",
            f"- revision_backend: `{outcome.revision_backend or 'unknown'}`",
            f"- feedback_batch_size: `{len(job.feedback_batch)}`",
            f"- auxiliary_screening_rejections: `{len(job.auxiliary_rejected_feedbacks)}`",
        ]

        if train_summary is not None:
            lines.extend(
                [
                    "",
                    "### Training Feedback Batch",
                    (
                        "- train accepted_accuracy (`task_evaluation.success` / accepted): "
                        f"`{_format_count_rate(train_summary.improved_cases, train_summary.accepted_cases)}`"
                    ),
                    f"- screened_cases: `{train_summary.screened_cases}`",
                    f"- accepted_cases: `{train_summary.accepted_cases}`",
                    f"- rejected_cases: `{train_summary.rejected_cases}`",
                    f"- accept_rate: `{_format_optional_rate(train_summary.accept_rate)}`",
                    f"- mean_score_delta: `{_format_optional_float(train_summary.mean_score_delta)}`",
                    f"- no_mutation: `{train_summary.no_mutation_cases}`",
                    f"- collision: `{train_summary.collision_cases}`",
                    f"- error: `{train_summary.error_cases}`",
                ]
            )

        if outcome.candidate is None:
            lines.extend(
                [
                    "",
                    "### Result",
                    "- revision_result: `invalid`",
                ]
            )
            print_md("\n".join(lines), title=f"Epoch {job.epoch:03d} Revision")
            return

        lines.extend(
            [
                "",
                "### Candidate",
                f"- class_name: `{outcome.candidate.class_name}`",
                f"- candidate_nid: `{outcome.candidate.block_nid}`",
                f"- mechanism: `{_preview_text(outcome.candidate.mechanism, limit=180)}`",
                "",
                "### Decision",
                "- revision_result: `accepted`",
                "- added_to_tree: `true`",
                f"- new_nid: `{new_nid or 'pending'}`",
                "- post_revision_evaluation: `future_forward_feedback`",
                "- revision_validation_mode: `none`",
            ]
        )
        print_md("\n".join(lines), title=f"Epoch {job.epoch:03d} Revision")

    def _log_revision_end(
        self,
        *,
        job_id: str,
        job: RevisionJob,
        class_name: str,
        revision_backend: str,
        result: str,
        elapsed_seconds: float,
        turns_consumed: int | None = None,
        assistant_turns: int | None = None,
        tool_events: int | None = None,
        new_nid: str | None = None,
        failure_error: str | None = None,
    ) -> None:
        logger.info(
            "Revision result | job_id=%s epoch=%03d block=%s:%s class=%s batch=%s backend=%s result=%s turns=%s assistant_turns=%s tool_events=%s elapsed_s=%.2f new_nid=%s error=%s",
            job_id,
            job.epoch,
            job.block_id,
            job.block_nid,
            class_name or "unknown",
            job.batch_label,
            revision_backend or "unknown",
            result,
            turns_consumed if turns_consumed is not None else "",
            assistant_turns if assistant_turns is not None else "",
            tool_events if tool_events is not None else "",
            elapsed_seconds,
            new_nid or "",
            failure_error or "",
        )

    def _read_revision_session_counts(self, *, job_id: str) -> dict[str, int | None]:
        session_meta_path = str((self._active_revision_jobs.get(job_id) or {}).get("session_meta_path") or "").strip()
        if not session_meta_path:
            return {
                "turns_consumed": None,
                "assistant_turns": None,
                "tool_events": None,
            }
        try:
            payload = json.loads(_read_text_if_exists(Path(session_meta_path)) or "{}")
        except json.JSONDecodeError:
            return {
                "turns_consumed": None,
                "assistant_turns": None,
                "tool_events": None,
            }
        return {
            "turns_consumed": payload.get("message_count"),
            "assistant_turns": payload.get("assistant_message_count"),
            "tool_events": payload.get("tool_event_count"),
        }

    @staticmethod
    def _epoch_budgets(
        *,
        num_epoch: int,
        target_epoch_sample_size: int,
        warmup_start_epoch_sample_size: int | None,
        warmup_epochs: int,
    ) -> list[int]:
        return [
            Trainer._resolve_epoch_sample_size(
                target_epoch_sample_size,
                epoch=epoch,
                warmup_start_epoch_sample_size=warmup_start_epoch_sample_size,
                warmup_epochs=warmup_epochs,
            )
            for epoch in range(1, max(1, int(num_epoch)) + 1)
        ]

    @staticmethod
    def _epoch_for_sample_index(sample_index: int, epoch_budgets: list[int]) -> int:
        if sample_index <= 0:
            return 1
        running = 0
        for epoch, budget in enumerate(epoch_budgets, start=1):
            running += int(budget)
            if sample_index <= running:
                return epoch
        return max(1, len(epoch_budgets))

    def _refresh_live_artifacts(
        self,
        sampled_contexts: SampledContext | list[SampledContext] | None,
        *,
        force_visual: bool = False,
    ) -> None:
        self._save_context_catalog(sampled_contexts)
        self._save_live_status()
        self._schedule_visualization_save(force=force_visual)

    async def _screen_sampled_blocks(
        self,
        *,
        sampled_context: SampledContext,
        protein_data: dict[str, Any],
        seq: str,
        sample_index: int,
    ) -> tuple[list[SelectedBlockNode], dict[str, Any] | None]:
        prefetched_bundle = await self._prefetch_wild_type_bundle(
            protein_data=protein_data,
            seq=seq,
            sample_index=sample_index,
            sampled_context=sampled_context,
        )
        if prefetched_bundle is None:
            self._refresh_live_artifacts(sampled_context, force_visual=False)
            return [], None

        screening_input = self._screening_input(
            protein_data,
            seq,
            wild_type_structure=prefetched_bundle.get("runtime_structure"),
        )
        structure_artifact = self._stage_structure_artifact(prefetched_bundle.get("runtime_structure"))
        accepted: list[SelectedBlockNode] = []
        rejected_feedbacks: list[BlockCaseFeedback] = []
        self.screened_samples += 1
        for selection in sampled_context.selections:
            screening_result = screen_selected_block(
                selection,
                screening_input,
                accept_threshold=self.accept_threshold,
            )
            self.screened_blocks += 1
            if screening_result.get("accepted"):
                accepted.append(selection)
                continue
            self.rejected_by_condition += 1
            rejected_feedbacks.append(
                self._build_screening_feedback(
                    selection=selection,
                    context_id=sampled_context.context_id,
                    protein_data=protein_data,
                    seq=seq,
                    screening_result=screening_result,
                    wild_type_structure=prefetched_bundle.get("sanitized_structure"),
                    structure_artifact=structure_artifact,
                    source_phase="screen",
                )
            )
        binding = self._resolve_configured_task_binding()
        reward_backend = binding.reward_backend
        if (
            not task_declares_structure_artifact(binding)
            and not accepted
            and rejected_feedbacks
            and prefetched_bundle.get("runtime_structure") is None
            and all(
                "wild-type structure is unavailable" in str(feedback.trajectory_digest or "")
                for feedback in rejected_feedbacks
            )
        ):
            raise RuntimeError(
                "All sampled blocks were rejected during screening because the active "
                f"`{binding.task_type}` task does not export `wild_type_structure` under the "
                f"`{reward_backend}` backend, but the current default strategy blocks require "
                "structure-aware inputs. Use a task pack that declares structure artifacts or add "
                "non-structure-aware blocks for this task."
            )
        if rejected_feedbacks:
            self._emit_live_event(
                "screening_rejected_forced_forward",
                sample_index=sample_index,
                sample_context_id=sampled_context.context_id,
                rejected_block_count=len(rejected_feedbacks),
            )
        self._refresh_live_artifacts(sampled_context, force_visual=False)
        return list(sampled_context.selections), prefetched_bundle

    def _accepted_forward_contexts(
        self,
        *,
        sampled_context: SampledContext,
        accepted_selections: list[SelectedBlockNode],
        prefetched_wild_type_bundle: dict[str, Any] | None,
        sample_index: int,
        epoch_budgets: list[int],
        max_contexts: int | None = None,
    ) -> list[tuple[int, SampledContext]]:
        if not accepted_selections:
            return []
        remaining_budget = max(0, self.total_forward_budget - self.forward_submitted)
        if remaining_budget <= 0:
            return []
        if max_contexts is None:
            max_contexts = remaining_budget
        allowed_count = max(0, min(remaining_budget, int(max_contexts)))
        if allowed_count <= 0:
            return []
        sorted_selections = sorted(
            accepted_selections,
            key=lambda item: (int(item.block_id), str(item.block_nid)),
        )
        allowed = sorted_selections[:allowed_count]
        truncated = sorted_selections[allowed_count:]
        for selection in truncated:
            self._emit_live_event(
                "screening_budget_truncated",
                sample_index=sample_index,
                sample_context_id=sampled_context.context_id,
                block_id=selection.block_id,
                block_nid=selection.block_nid,
            )
        trace_lookup = {
            int(item.get("block_id")): item for item in sampled_context.sampling_trace if item.get("block_id") is not None
        }
        forward_contexts: list[tuple[int, SampledContext]] = []
        for selection in allowed:
            submission_index = self.forward_submitted + len(forward_contexts) + 1
            epoch = self._epoch_for_sample_index(submission_index, epoch_budgets)
            sampling_trace = [trace_lookup.get(selection.block_id)] if trace_lookup.get(selection.block_id) else []
            forward_contexts.append(
                (
                    epoch,
                    self._single_block_context(
                        selection,
                        phase="train",
                        epoch=epoch,
                        label=(
                            f"sample{sample_index:05d}.block{selection.block_id}."
                            f"{selection.block_nid}"
                        ),
                        require_threshold_acceptance=False,
                        execute_rejected_conditions=True,
                        sampling_trace=sampling_trace,
                        extra_metadata={
                            "sample_group_id": sampled_context.context_id,
                            "prefetched_wild_type_bundle": prefetched_wild_type_bundle,
                        },
                    ),
                )
            )
        return forward_contexts

    def _handle_completed_forward_case(
        self,
        *,
        case: ContextCaseResult,
        sampled_context: SampledContext,
        sample_index: int,
    ) -> None:
        if len(sampled_context.selections) != 1:
            raise RuntimeError(
                "Forward case isolation violated: each forward context must contain exactly one selected block."
            )
        self._log_case_result(case)
        self._completion_timestamps.append(time.time())
        self._recent_completed_cases.appendleft(self._serialize_case_for_live_status(case))
        if case.improved:
            self.forward_improved += 1
        feedbacks = self._build_block_feedbacks(case, source_phase="forward")
        self._record_block_feedbacks(feedbacks)

        grouped_feedbacks: dict[tuple[int, str], list[BlockCaseFeedback]] = {}
        for feedback in feedbacks:
            grouped_feedbacks.setdefault((feedback.block_id, feedback.block_nid), []).append(feedback)

        for (block_id, block_nid), feedback_group in grouped_feedbacks.items():
            summary = summarize_block_feedbacks(
                block_id=block_id,
                block_nid=block_nid,
                epoch=self.epoch,
                phase="train",
                feedbacks=feedback_group,
                total_cases_override=1,
            )
            self._save_feedback_summary(summary, suffix=f"sample{sample_index:05d}")

        batch_metrics = self._collect_batch_metrics([case], grouped_feedbacks)
        self._save_context_run_summary(
            sampled_context=sampled_context,
            cases=[case],
            batch_metrics=batch_metrics,
            batch_label=f"sample{sample_index:05d}",
        )
        self._emit_live_event(
            "forward_completed",
            sample_id=case.sample_id,
            context_id=case.context_id,
            action=self._reported_case_action(case),
            score_delta=case.score_delta,
            evaluation_success=case.improved,
        )
        self._refresh_live_artifacts(sampled_context, force_visual=False)

    def _schedule_ready_revision_jobs(self, *, epoch: int) -> None:
        if self._shutdown_requested:
            return
        max_jobs = None
        if self.max_pending_revision_jobs is not None:
            remaining_capacity = max(0, self.max_pending_revision_jobs - len(self._active_revision_jobs))
            if remaining_capacity <= 0:
                return
            max_jobs = remaining_capacity
        jobs = self._build_revision_jobs(
            epoch=epoch,
            max_jobs=max_jobs,
        )
        if not jobs:
            return
        for job in jobs:
            job_id = f"{job.block_id}:{job.block_nid}:e{job.epoch:03d}:{job.batch_label}"
            self.revision_jobs_submitted += 1
            self._active_revision_jobs[job_id] = {
                "job_id": job_id,
                "block_id": job.block_id,
                "block_nid": job.block_nid,
                "epoch": job.epoch,
                "batch": job.batch_label,
                "status": "queued",
                "feedback_batch_size": len(job.feedback_batch),
                "auxiliary_rejected_feedback_count": len(job.auxiliary_rejected_feedbacks),
                "feedback_cursor_start": job.feedback_cursor_start,
                "feedback_cursor_end": job.feedback_cursor_end,
                "rejected_feedback_cursor_start": job.rejected_feedback_cursor_start,
                "rejected_feedback_cursor_end": job.rejected_feedback_cursor_end,
                "structure_cache_paths": sorted(
                    {
                        path
                        for feedback in [*job.feedback_batch, *job.auxiliary_rejected_feedbacks]
                        for path in self._structure_cache_paths_from_feedback_payload(feedback)
                    }
                ),
                "updated_at": _utc_now_str(),
            }
            node_data = self.block_trees[job.block_id].data(job.block_nid)
            node_data.last_revision_status = f"queued:{job.batch_label}"
            self._emit_live_event(
                "revision_queued",
                job_id=job_id,
                block_id=job.block_id,
                block_nid=job.block_nid,
                batch=job.batch_label,
            )
            task = asyncio.create_task(self._run_revision_job_managed(job=job, job_id=job_id))
            self._pending_revision_tasks.add(task)
            task.add_done_callback(self._pending_revision_tasks.discard)
        self._cleanup_staged_structure_cache()
        self._refresh_live_artifacts(None, force_visual=False)

    async def _run_revision_job_managed(self, *, job: RevisionJob, job_id: str) -> None:
        self._ensure_runtime_primitives()
        assert self._revision_worker_semaphore is not None
        node_data = self.block_trees[job.block_id].data(job.block_nid)
        current_source = self.block_trees[job.block_id].content(job.block_nid)
        current_block = inspect_strategy_block_source(
            current_source,
            block_id=job.block_id,
            block_nid=job.block_nid,
        )
        node_op_types = ",".join(
            str(op.get("op") or "").strip()
            for op in list(node_data.op_list or [])
            if str(op.get("op") or "").strip()
        )
        revision_backend = str(self.revision_backend.load_config().backend or "").strip()
        outcome: RevisionOutcome | None = None
        revision_cancelled = False
        async with self._revision_worker_semaphore:
            revision_started_at = time.monotonic()
            self.revision_jobs_running += 1
            self._active_revision_jobs[job_id]["status"] = "running"
            self._active_revision_jobs[job_id]["updated_at"] = _utc_now_str()
            node_data.last_revision_status = f"running:{job.batch_label}"
            logger.info(
                "Revision start | job_id=%s epoch=%03d block=%s:%s class=%s batch=%s backend=%s node_ops=%s revision_op=%s feedback_batch_size=%s auxiliary_screening_rejections=%s mechanism=%s",
                job_id,
                job.epoch,
                job.block_id,
                job.block_nid,
                current_block.class_name,
                job.batch_label,
                revision_backend or "unknown",
                node_op_types or "unknown",
                "REPLACE",
                len(job.feedback_batch),
                len(job.auxiliary_rejected_feedbacks),
                _preview_text(current_block.mechanism, limit=180),
            )
            self._emit_live_event(
                "revision_started",
                job_id=job_id,
                block_id=job.block_id,
                block_nid=job.block_nid,
                batch=job.batch_label,
            )
            self._refresh_live_artifacts(None, force_visual=False)
            try:
                outcome = await self._run_revision_job(job)
                new_nid = None
                if outcome.candidate is not None:
                    parent_source = self.block_trees[job.block_id].content(job.block_nid)
                    new_nid = self.block_trees[job.block_id].add_op(
                        op_list=[{"op": "REPLACE", "old": parent_source, "new": outcome.candidate.source}],
                        parent_nid=job.block_nid,
                    )
                    child_node = self.block_trees[job.block_id].data(new_nid)
                    child_node.last_revision_status = "created"
                    child_node.last_updated_at = _utc_now_str()
                    self.child_nodes_created += 1

                    decision = {
                        "added_to_tree": True,
                        "revision_batch": job.batch_label,
                        "new_nid": new_nid,
                        "evaluation_mode": "future_forward_feedback",
                        "train_summary": (
                            outcome.train_summary.to_run_record()
                            if outcome.train_summary is not None
                            else None
                        ),
                    }
                    decision_stem = self._artifact_stem(
                        f"block_{job.block_id}.{job.block_nid}.e{job.epoch:03d}",
                        suffix=job.artifact_suffix,
                    )
                    job_paths = self.revision_backend.job_paths(run_dir=self.run_dir, job_id=job_id)
                    analysis_artifact_path = self._save_revision_analysis_artifact(
                        source_path=job_paths.analysis_output_path,
                        artifact_stem=decision_stem,
                    )
                    recorded_analysis_path = analysis_artifact_path or str(job_paths.analysis_output_path)
                    self._record_successful_revision_history(
                        block_id=job.block_id,
                        block_nid=job.block_nid,
                        epoch=job.epoch,
                        batch_label=job.batch_label,
                        child_nid=new_nid,
                        analysis_path=recorded_analysis_path,
                    )
                    self._save_log(
                        self.run_dir / "code_agent" / f"{decision_stem}.decision.json",
                        json.dumps(
                            {
                                **decision,
                                "analysis_path": recorded_analysis_path,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                    )
                    node_data.completed_feedback_cursor = max(
                        self._completed_feedback_cursor(node_data),
                        int(job.feedback_cursor_end),
                    )
                    node_data.completed_rejected_feedback_cursor = max(
                        self._completed_rejected_feedback_cursor(node_data),
                        int(job.rejected_feedback_cursor_end),
                    )
                    node_data.last_revision_status = f"completed:{job.batch_label}"
                    node_data.last_updated_at = _utc_now_str()
                    self._recent_revisions.appendleft(
                        {
                            "job_id": job_id,
                            "block_id": job.block_id,
                            "block_nid": job.block_nid,
                            "batch": job.batch_label,
                            "candidate_mechanism": outcome.candidate.mechanism,
                            "new_nid": new_nid,
                            "analysis_path": recorded_analysis_path,
                            "evaluation_mode": "future_forward_feedback",
                            "updated_at": _utc_now_str(),
                        }
                    )
                    self._emit_live_event(
                        "revision_child_added",
                        job_id=job_id,
                        block_id=job.block_id,
                        parent_nid=job.block_nid,
                        new_nid=new_nid,
                        evaluation_mode="future_forward_feedback",
                    )
                    self._print_revision_summary(
                        outcome,
                        new_nid=new_nid,
                    )
                    revision_counts = self._read_revision_session_counts(job_id=job_id)
                    self._log_revision_end(
                        job_id=job_id,
                        job=job,
                        class_name=current_block.class_name,
                        revision_backend=outcome.revision_backend,
                        result="accepted",
                        elapsed_seconds=time.monotonic() - revision_started_at,
                        turns_consumed=revision_counts.get("turns_consumed"),
                        assistant_turns=revision_counts.get("assistant_turns"),
                        tool_events=revision_counts.get("tool_events"),
                        new_nid=new_nid,
                    )
                    logger.info(
                        "Added child block for block_id=%s parent_nid=%s new_nid=%s; candidate will be evaluated by future forward feedback only",
                        job.block_id,
                        job.block_nid,
                        new_nid,
                    )
                    self._save_blocks()
                else:
                    node_data.last_revision_status = f"invalid:{job.batch_label}"
                    node_data.last_updated_at = _utc_now_str()
                    self._recent_revisions.appendleft(
                        {
                            "job_id": job_id,
                            "block_id": job.block_id,
                            "block_nid": job.block_nid,
                            "batch": job.batch_label,
                            "candidate_mechanism": None,
                            "new_nid": None,
                            "updated_at": _utc_now_str(),
                        }
                    )
                    self._emit_live_event(
                        "revision_invalid",
                        job_id=job_id,
                        block_id=job.block_id,
                        block_nid=job.block_nid,
                        batch=job.batch_label,
                    )
                    self._print_revision_summary(outcome)
                    revision_counts = self._read_revision_session_counts(job_id=job_id)
                    self._log_revision_end(
                        job_id=job_id,
                        job=job,
                        class_name=current_block.class_name,
                        revision_backend=outcome.revision_backend,
                        result="invalid",
                        elapsed_seconds=time.monotonic() - revision_started_at,
                        turns_consumed=revision_counts.get("turns_consumed"),
                        assistant_turns=revision_counts.get("assistant_turns"),
                        tool_events=revision_counts.get("tool_events"),
                    )
            except asyncio.CancelledError:
                revision_cancelled = True
                self._shutdown_requested = True
                node_data.last_revision_status = f"cancelled:{job.batch_label}"
                node_data.last_updated_at = _utc_now_str()
                if job_id in self._active_revision_jobs:
                    self._active_revision_jobs[job_id].update(
                        {
                            "status": "cancelled",
                            "updated_at": _utc_now_str(),
                        }
                    )
                revision_counts = self._read_revision_session_counts(job_id=job_id)
                self._log_revision_end(
                    job_id=job_id,
                    job=job,
                    class_name=current_block.class_name,
                    revision_backend=(outcome.revision_backend if outcome is not None else revision_backend),
                    result="cancelled",
                    elapsed_seconds=time.monotonic() - revision_started_at,
                    turns_consumed=revision_counts.get("turns_consumed"),
                    assistant_turns=revision_counts.get("assistant_turns"),
                    tool_events=revision_counts.get("tool_events"),
                    failure_error="CancelledError",
                )
                self._emit_live_event(
                    "revision_cancelled",
                    job_id=job_id,
                    block_id=job.block_id,
                    block_nid=job.block_nid,
                    batch=job.batch_label,
                    error="CancelledError",
                )
                raise
            except Exception as exc:
                node_data.last_revision_status = f"failed:{job.batch_label}"
                node_data.last_updated_at = _utc_now_str()
                logger.exception("Revision job %s failed: %s", job_id, exc)
                revision_counts = self._read_revision_session_counts(job_id=job_id)
                if outcome is not None:
                    self._log_revision_end(
                        job_id=job_id,
                        job=job,
                        class_name=current_block.class_name,
                        revision_backend=outcome.revision_backend,
                        result="failed",
                        elapsed_seconds=time.monotonic() - revision_started_at,
                        turns_consumed=revision_counts.get("turns_consumed"),
                        assistant_turns=revision_counts.get("assistant_turns"),
                        tool_events=revision_counts.get("tool_events"),
                        failure_error=str(exc),
                    )
                else:
                    self._log_revision_end(
                        job_id=job_id,
                        job=job,
                        class_name=current_block.class_name,
                        revision_backend=revision_backend,
                        result="failed",
                        elapsed_seconds=time.monotonic() - revision_started_at,
                        turns_consumed=revision_counts.get("turns_consumed"),
                        assistant_turns=revision_counts.get("assistant_turns"),
                        tool_events=revision_counts.get("tool_events"),
                        failure_error=str(exc),
                    )
                self._emit_live_event(
                    "revision_failed",
                    job_id=job_id,
                    block_id=job.block_id,
                    block_nid=job.block_nid,
                    batch=job.batch_label,
                    error=str(exc),
                )
            finally:
                self.revision_jobs_running = max(0, self.revision_jobs_running - 1)
                self.revision_jobs_completed += 1
                if not revision_cancelled:
                    self._maybe_save_periodic_best_candidate_checkpoint()
                self._active_revision_jobs.pop(job_id, None)
                self._cleanup_staged_structure_cache()
                if not revision_cancelled and not self._shutdown_requested:
                    self._schedule_ready_revision_jobs(epoch=max(self.epoch, job.epoch))
                self._refresh_live_artifacts(None, force_visual=True)

    async def train(
        self,
        train_dataset,
        val_dataset=None,
        num_epoch: int = 100,
        epoch_sample_size: int | None = None,
        warmup_start_epoch_sample_size: int | None = None,
        warmup_epochs: int = 0,
        batchsize: int | None = None,
        max_forward_cases: int | None = None,
    ):
        train_records = list(train_dataset)
        if not train_records:
            logger.warning("Training dataset is empty, stop training.")
            return
        if epoch_sample_size is not None:
            self.epoch_sample_size = max(1, int(epoch_sample_size))
        elif batchsize is not None:
            self.epoch_sample_size = max(1, int(batchsize))
        if max_forward_cases is not None:
            self.max_forward_cases = max(1, int(max_forward_cases))
        self.evaluation_batch_size = self.epoch_sample_size
        if val_dataset is not None:
            logger.debug("val_dataset is currently unused in code_block_trainer.train(); ignoring it.")
        if self.contexts_per_epoch is not None:
            logger.warning(
                "contexts_per_epoch=%s is ignored in streaming mode; each accepted block now gets its own isolated forward context.",
                self.contexts_per_epoch,
            )
        await self._ensure_revision_backend_ready()
        self._shutdown_requested = False

        epoch_budgets = self._epoch_budgets(
            num_epoch=num_epoch,
            target_epoch_sample_size=self.epoch_sample_size,
            warmup_start_epoch_sample_size=warmup_start_epoch_sample_size,
            warmup_epochs=warmup_epochs,
        )
        self.total_forward_budget = self.max_forward_cases if self.max_forward_cases is not None else sum(epoch_budgets)
        approx_dataset_passes = self.total_forward_budget / max(1, len(train_records))
        self.screened_samples = 0
        self.screened_blocks = 0
        self.rejected_by_condition = 0
        self.structure_skipped_samples = 0
        self.forward_submitted = 0
        self.forward_completed = 0
        self.forward_failed = 0
        self.forward_improved = 0
        self.child_nodes_created = 0
        self.revision_jobs_submitted = 0
        self.revision_jobs_completed = 0
        self.revision_jobs_running = 0
        self._last_sampling_blocked_state = None
        self._last_best_candidate_revision_checkpoint = 0
        self._checkpoints_to_evaluate.clear()
        self._ensure_runtime_primitives()
        self._refresh_live_artifacts(None, force_visual=True)

        logger.info(
            "Start streaming code block training for %s forward cases (epochs=%s target_epoch_sample_size=%s warmup_start=%s warmup_epochs=%s max_inflight_case_executions=%s max_revision_workers=%s max_pending_revision_jobs=%s)",
            self.total_forward_budget,
            num_epoch,
            self.epoch_sample_size,
            warmup_start_epoch_sample_size if warmup_start_epoch_sample_size is not None else "disabled",
            max(0, int(warmup_epochs)),
            self.max_inflight_case_executions,
            self.max_revision_workers,
            self.max_pending_revision_jobs,
        )
        if self.max_forward_cases is None:
            logger.warning(
                "Streaming mode interprets epoch_sample_size=%s as the forward-case budget per reporting epoch, not as a full dataset pass. "
                "With train_records=%s and num_epoch=%s, this run will execute %s forward cases total (approx %.3f dataset passes). "
                "Use max_forward_cases for an explicit global budget.",
                self.epoch_sample_size,
                len(train_records),
                num_epoch,
                self.total_forward_budget,
                approx_dataset_passes,
            )
        else:
            logger.info(
                "Streaming mode uses explicit max_forward_cases=%s (approx %.3f dataset passes over %s train records). "
                "epoch_sample_size=%s now only affects reporting epoch boundaries and warmup interpolation.",
                self.total_forward_budget,
                approx_dataset_passes,
                len(train_records),
                self.epoch_sample_size,
            )

        stream = self._training_record_stream(train_records)
        active_forward_tasks: dict[asyncio.Task, tuple[int, SampledContext]] = {}
        sample_group_structures: dict[str, dict[str, Any]] = {}
        raw_sample_index = 0

        while self.forward_completed < self.total_forward_budget or active_forward_tasks:
            await self._evaluate_pending_checkpoints()
            self._schedule_ready_revision_jobs(epoch=self.epoch)
            submission_limit = self._effective_forward_submission_limit()
            if (
                self.forward_submitted < self.total_forward_budget
                and len(active_forward_tasks) < submission_limit
            ):
                epoch_hint = self._epoch_for_sample_index(
                    max(1, self.forward_submitted + 1),
                    epoch_budgets,
                )
                self.epoch = epoch_hint
                revision_backlog_pause = self._revision_backlog_pause_payload()
                if revision_backlog_pause is not None:
                    self._emit_live_event(
                        "forward_revision_backlog_blocked",
                        epoch=self.epoch,
                        **revision_backlog_pause,
                    )
                    if self._pending_revision_tasks:
                        await asyncio.wait(
                            list(self._pending_revision_tasks),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        continue
                    self._schedule_ready_revision_jobs(epoch=self.epoch)
                    if self._pending_revision_tasks:
                        await asyncio.wait(
                            list(self._pending_revision_tasks),
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        continue
                    if not active_forward_tasks:
                        deadlock_message = (
                            "Forward revision backlog deadlock: revision backlog estimate "
                            f"{revision_backlog_pause['backlog_estimate']} reached max_pending_revision_jobs="
                            f"{revision_backlog_pause['max_pending_revision_jobs']}, but no pending revision "
                            "task can unblock forward submission."
                        )
                        self._emit_live_event(
                            "forward_revision_backlog_deadlock",
                            epoch=self.epoch,
                            **revision_backlog_pause,
                            error=deadlock_message,
                        )
                        raise RuntimeError(deadlock_message)
                else:
                    eligibility_snapshot = self._sampling_eligibility_snapshot()
                    blocked_block_ids = list(eligibility_snapshot.get("blocked_block_ids") or [])
                    if blocked_block_ids:
                        blocked_payload = self._sampling_blocked_payload(eligibility_snapshot)
                        self._last_sampling_blocked_state = {
                            "epoch": self.epoch,
                            "blocked_block_ids": blocked_block_ids,
                            "blocked_blocks": blocked_payload,
                            "updated_at": _utc_now_str(),
                        }
                        self._emit_live_event(
                            "forward_sampling_blocked",
                            epoch=self.epoch,
                            blocked_block_ids=blocked_block_ids,
                            blocked_blocks=blocked_payload,
                        )
                        if self._pending_revision_tasks:
                            await asyncio.wait(
                                list(self._pending_revision_tasks),
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            continue
                        self._schedule_ready_revision_jobs(epoch=self.epoch)
                        if self._pending_revision_tasks:
                            await asyncio.wait(
                                list(self._pending_revision_tasks),
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            continue
                        if self._has_schedulable_revision_work():
                            deadlock_message = (
                                self._sampling_deadlock_message(eligibility_snapshot)
                                + " Schedulable revision work was detected but no pending revision task "
                                "was materialized."
                            )
                            self._emit_live_event(
                                "forward_sampling_deadlock",
                                epoch=self.epoch,
                                blocked_block_ids=blocked_block_ids,
                                blocked_blocks=blocked_payload,
                                error=deadlock_message,
                            )
                            raise RuntimeError(deadlock_message)
                        deadlock_message = self._sampling_deadlock_message(eligibility_snapshot)
                        self._emit_live_event(
                            "forward_sampling_deadlock",
                            epoch=self.epoch,
                            blocked_block_ids=blocked_block_ids,
                            blocked_blocks=blocked_payload,
                            error=deadlock_message,
                        )
                        raise RuntimeError(deadlock_message)

                    self._last_sampling_blocked_state = None
                    raw_sample_index += 1
                    protein_data, seq = next(stream)
                    sampled_context = self._sample_block_bundle(
                        phase="train",
                        epoch=epoch_hint,
                        label=f"sampled_blocks_sample{raw_sample_index:05d}",
                    )
                    accepted_selections, prefetched_wild_type_bundle = await self._screen_sampled_blocks(
                        sampled_context=sampled_context,
                        protein_data=protein_data,
                        seq=seq,
                        sample_index=raw_sample_index,
                    )
                    if prefetched_wild_type_bundle is None:
                        continue
                    forward_contexts = self._accepted_forward_contexts(
                        sampled_context=sampled_context,
                        accepted_selections=accepted_selections,
                        prefetched_wild_type_bundle=prefetched_wild_type_bundle,
                        sample_index=raw_sample_index,
                        epoch_budgets=epoch_budgets,
                    )
                    if forward_contexts:
                        sample_group_structures[sampled_context.context_id] = {
                            "bundle": prefetched_wild_type_bundle,
                            "remaining": len(forward_contexts),
                        }
                    else:
                        self._release_prefetched_bundle_cache(prefetched_wild_type_bundle)
                        self._release_prefetched_wild_type_bundle(prefetched_wild_type_bundle)
                    for forward_epoch, forward_context in forward_contexts:
                        forward_index = self.forward_submitted + 1
                        task = asyncio.create_task(
                            self._run_case_with_capacity(
                                forward_context,
                                protein_data,
                                seq,
                                is_revision=False,
                            )
                        )
                        self._pending_forward_tasks.add(task)
                        active_forward_tasks[task] = (forward_index, forward_context)
                        self.forward_submitted += 1
                        self._emit_live_event(
                            "forward_submitted",
                            sample_index=forward_index,
                            sample_id=_sample_id_from_protein_data(protein_data),
                            context_id=forward_context.context_id,
                            sample_context_id=sampled_context.context_id,
                            block_id=forward_context.selections[0].block_id if forward_context.selections else None,
                            block_nid=forward_context.selections[0].block_nid if forward_context.selections else None,
                        )
                        self.epoch = forward_epoch
                    self._refresh_live_artifacts(sampled_context, force_visual=False)
                    if not active_forward_tasks:
                        continue

            if not active_forward_tasks:
                if self.forward_completed >= self.total_forward_budget:
                    break
                if submission_limit <= 0 and self._pending_revision_tasks:
                    await asyncio.wait(
                        list(self._pending_revision_tasks),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    continue
                break

            done, _pending = await asyncio.wait(
                active_forward_tasks.keys(),
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in done:
                self._pending_forward_tasks.discard(task)
                sample_index, sampled_context = active_forward_tasks.pop(task)
                try:
                    case = task.result()
                except Exception as exc:
                    self.forward_completed += 1
                    self.forward_failed += 1
                    logger.exception("Forward case sample_index=%s failed: %s", sample_index, exc)
                    self._emit_live_event(
                        "forward_failed",
                        sample_index=sample_index,
                        error=str(exc),
                    )
                    self._refresh_live_artifacts(sampled_context, force_visual=False)
                    sample_group_id = None
                    if sampled_context.program is not None:
                        sample_group_id = (
                            sampled_context.program.metadata or {}
                        ).get("sample_group_id")
                    if sample_group_id in sample_group_structures:
                        sample_group_structures[sample_group_id]["remaining"] -= 1
                        if sample_group_structures[sample_group_id]["remaining"] <= 0:
                            self._release_prefetched_bundle_cache(
                                sample_group_structures[sample_group_id]["bundle"]
                            )
                            self._release_prefetched_wild_type_bundle(
                                sample_group_structures[sample_group_id]["bundle"]
                            )
                            sample_group_structures.pop(sample_group_id, None)
                    continue

                self.forward_completed += 1
                self.epoch = self._epoch_for_sample_index(sample_index, epoch_budgets)
                self._handle_completed_forward_case(
                    case=case,
                    sampled_context=sampled_context,
                    sample_index=sample_index,
                )
                sample_group_id = case.sample_group_id
                if sample_group_id in sample_group_structures:
                    sample_group_structures[sample_group_id]["remaining"] -= 1
                    if sample_group_structures[sample_group_id]["remaining"] <= 0:
                        self._release_prefetched_bundle_cache(
                            sample_group_structures[sample_group_id]["bundle"]
                        )
                        self._release_prefetched_wild_type_bundle(
                            sample_group_structures[sample_group_id]["bundle"]
                        )
                        sample_group_structures.pop(sample_group_id, None)
                self._schedule_ready_revision_jobs(epoch=self.epoch)

        while True:
            await self._evaluate_pending_checkpoints()
            self._schedule_ready_revision_jobs(epoch=self.epoch)
            if not self._pending_revision_tasks:
                break
            await asyncio.gather(*list(self._pending_revision_tasks))
        for item in list(sample_group_structures.values()):
            self._release_prefetched_bundle_cache(item.get("bundle"))
            self._release_prefetched_wild_type_bundle(item.get("bundle"))
        self._cleanup_staged_structure_cache()
        self._save_blocks()
        self._save_best_candidate_checkpoint(
            revision_count=self.revision_jobs_completed,
            reason="training_complete",
        )
        self._refresh_live_artifacts(None, force_visual=True)

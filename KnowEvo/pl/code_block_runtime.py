from __future__ import annotations

from copy import deepcopy
import inspect
import json
from pathlib import Path
import tempfile
import textwrap
import time
import traceback
import types
import uuid
from dataclasses import dataclass
from typing import Any

from .code_exec import DEFAULT_ALLOWED_MUTATION_TYPES, resolve_allowed_mutation_types
from .legacy_compat import warn_legacy_field_read
from .task import get_task_definition


@dataclass(frozen=True)
class SelectedBlockNode:
    block_id: int
    block_nid: str
    class_name: str
    mechanism: str
    source: str
    selection_total: int = 0
    selection_success: int = 0

    def runtime_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "block_nid": self.block_nid,
            "class_name": self.class_name,
            "mechanism": self.mechanism,
            "selection_total": self.selection_total,
            "selection_success": self.selection_success,
        }


BLOCK_OVERUSE_MARGIN = 5
BLOCK_VISIBLE_INPUT_KEYS = (
    "sequence",
    "protein_data",
    "constraints",
    "objective",
    "task_artifacts",
)
BLOCK_VISIBLE_INPUT_KEY_SET = frozenset(BLOCK_VISIBLE_INPUT_KEYS)
TRACE_EVENT_LIMIT = 24
TRACE_LIST_LIMIT = 8
TRACE_DICT_LIMIT = 10
TRACE_TEXT_LIMIT = 240
TRACE_TRACEBACK_LIMIT = 1600
TRAJECTORY_MIN_REPORTED_EVENTS = 4
TRAJECTORY_MIN_DATA_EVENTS = 3
RUNTIME_MANAGED_TRACE_STAGES = frozenset(
    {
        "condition",
        "condition_normalization",
        "acceptance",
        "action",
        "mutation_normalization",
        "mutation_filter",
        "collision",
        "mutation_limit",
        "mutation_accept",
    }
)
STRUCTURE_TRACE_STAGES = frozenset(
    {
        "structure_load",
        "structure_features",
        "structure_analysis",
        "structure_filtering",
    }
)
TASK_ARTIFACT_TRACE_STAGES = frozenset(
    {
        "artifact_load",
        "artifact_features",
        "artifact_analysis",
        "artifact_filtering",
        *STRUCTURE_TRACE_STAGES,
    }
)
CONDITION_TRACE_STAGES = frozenset(
    {
        "condition_features",
        "condition_scoring",
        "condition_decision",
    }
)
ACTION_TRACE_STAGES = frozenset(
    {
        "candidate_filtering",
        "action_ranking",
        "action_guardrail",
        "action_noop",
        "mutation_emit",
    }
)
TRAJECTORY_VALIDATION_CASES = (
    {
        "case_name": "sequence_only",
        "sequence": "ACDEFGHIK",
        "task_type": "solubility",
        "with_structure": False,
    },
    {
        "case_name": "gly_surface",
        "sequence": "AGSGTGNGQGGAAGSTGQ",
        "task_type": "stability",
        "with_structure": True,
    },
    {
        "case_name": "pro_surface",
        "sequence": "APVPAEPVPAEPVPAA",
        "task_type": "stability",
        "with_structure": True,
    },
    {
        "case_name": "polar_cluster",
        "sequence": "DENSEQSTDENQSTDE",
        "task_type": "stability",
        "with_structure": True,
    },
    {
        "case_name": "mixed_panel",
        "sequence": "GPDENQSTAGPDEQST",
        "task_type": "stability",
        "with_structure": True,
    },
)


def _normalize_validation_cases(validation_cases: Any) -> tuple[dict[str, Any], ...]:
    if validation_cases is None:
        return tuple(dict(case) for case in TRAJECTORY_VALIDATION_CASES)

    normalized_cases: list[dict[str, Any]] = []
    for index, case in enumerate(validation_cases, start=1):
        if isinstance(case, dict):
            metadata = dict(case.get("metadata") or {})
            required_artifacts = list(case.get("required_artifacts") or metadata.get("required_artifacts") or [])
            normalized_cases.append(
                {
                    "case_name": str(case.get("case_name") or case.get("case_id") or f"case-{index:02d}"),
                    "sequence": str(case.get("sequence") or metadata.get("sequence") or "ACDEFGHIK"),
                    "task_type": str(case.get("task_type") or metadata.get("task_type") or "stability"),
                    "with_structure": bool(
                        case.get("with_structure")
                        or metadata.get("with_structure")
                        or ("wild_type_structure" in required_artifacts)
                    ),
                }
            )
            continue

        case_id = str(getattr(case, "case_id", "") or f"case-{index:02d}")
        case_metadata = dict(getattr(case, "metadata", {}) or {})
        required_artifacts = list(getattr(case, "required_artifacts", ()) or ())
        normalized_cases.append(
            {
                "case_name": case_id,
                "sequence": str(case_metadata.get("sequence") or "ACDEFGHIK"),
                "task_type": str(case_metadata.get("task_type") or "stability"),
                "with_structure": bool(
                    case_metadata.get("with_structure")
                    or ("wild_type_structure" in required_artifacts)
                ),
            }
        )

    return tuple(normalized_cases)


def inspect_strategy_block_source(
    source: str,
    *,
    block_id: int,
    block_nid: str,
    source_label: str = "<strategy-block>",
) -> SelectedBlockNode:
    normalized = textwrap.dedent(source).strip()
    if not normalized:
        raise ValueError("Strategy block source is empty")

    module_name = f"KnowEvo_strategy_block_{block_id}_{block_nid}_{uuid.uuid4().hex}"
    module = types.ModuleType(module_name)
    exec(compile(normalized, source_label, "exec"), module.__dict__)

    candidates: list[tuple[str, type[Any]]] = []
    for name, value in module.__dict__.items():
        if not inspect.isclass(value):
            continue
        if value.__module__ != module_name:
            continue
        if callable(getattr(value, "condition", None)) and callable(getattr(value, "action", None)):
            candidates.append((name, value))

    if len(candidates) != 1:
        raise ValueError(
            "Strategy block source must define exactly one class with condition() and action() methods"
        )

    class_name, strategy_cls = candidates[0]
    try:
        strategy = strategy_cls()
    except Exception as exc:
        raise ValueError(f"Strategy block class {class_name} must be instantiable without arguments: {exc}") from exc

    mechanism = getattr(strategy, "mechanism", None)
    if not isinstance(mechanism, str) or not mechanism.strip():
        raise ValueError(f"Strategy block class {class_name} must define non-empty `mechanism: str`")

    return SelectedBlockNode(
        block_id=int(block_id),
        block_nid=str(block_nid),
        class_name=class_name,
        mechanism=mechanism.strip(),
        source=normalized,
    )


def build_context_program_source(
    selected_blocks: list[SelectedBlockNode],
    *,
    execution_mode: str = "competitive",
    accept_threshold: float = 0.5,
    require_threshold_acceptance: bool = False,
    execute_rejected_conditions: bool = False,
) -> str:
    if not selected_blocks:
        raise ValueError("selected_blocks must not be empty")
    if execution_mode not in {"competitive", "threshold"}:
        raise ValueError(f"Unsupported execution_mode {execution_mode!r}")
    if execution_mode == "threshold" and len(selected_blocks) != 1:
        raise ValueError("threshold execution_mode requires exactly one selected block")

    def _strip_future_annotations_import(source: str) -> str:
        lines = source.strip().splitlines()
        filtered = [line for line in lines if line.strip() != "from __future__ import annotations"]
        return "\n".join(filtered).strip()

    block_sources = "\n\n\n".join(_strip_future_annotations_import(block.source) for block in selected_blocks)
    block_specs = [block.runtime_dict() for block in selected_blocks]
    block_specs_json = json.dumps(block_specs, ensure_ascii=False, indent=2)
    parts = [
        "from __future__ import annotations",
        "",
        "from KnowEvo.pl.code_block_runtime import run_context_scheduler",
        "",
        block_sources,
        "",
        f"_SELECTED_BLOCK_SPECS = {block_specs_json}",
        "",
        "def _instantiate_selected_blocks():",
        "    strategies = []",
        "    for spec in _SELECTED_BLOCK_SPECS:",
        '        strategy_cls = globals()[spec["class_name"]]',
        "        strategy = strategy_cls()",
        '        strategy.block_id = int(spec["block_id"])',
        '        strategy.block_nid = str(spec["block_nid"])',
        '        strategy.selection_total = int(spec.get("selection_total", 0) or 0)',
        '        strategy.selection_success = int(spec.get("selection_success", 0) or 0)',
        '        mechanism = getattr(strategy, "mechanism", None)',
        "        if not isinstance(mechanism, str) or not mechanism.strip():",
        '            raise ValueError(f"Selected block {spec[\'class_name\']} must expose a non-empty mechanism string")',
        "        strategy.mechanism = mechanism.strip()",
        "        strategies.append(strategy)",
        "    return strategies",
        "",
        "def generate_mutations(input_data):",
        "    return run_context_scheduler(",
        "        _instantiate_selected_blocks(),",
        "        input_data,",
        "        selected_block_nodes=_SELECTED_BLOCK_SPECS,",
        f"        execution_mode={execution_mode!r},",
        f"        accept_threshold={float(accept_threshold)!r},",
        f"        require_threshold_acceptance={bool(require_threshold_acceptance)!r},",
        f"        execute_rejected_conditions={bool(execute_rejected_conditions)!r},",
        "    )",
        "",
    ]
    return "\n".join(parts)


def _clip_text(value: Any, *, limit: int = TRACE_TEXT_LIMIT) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _clip_multiline_text(value: Any, *, limit: int = TRACE_TRACEBACK_LIMIT) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _sanitize_trace_data(value: Any, *, depth: int = 0) -> Any:
    if depth >= 3:
        return _clip_text(repr(value), limit=120)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _clip_text(value)
    if isinstance(value, dict):
        items: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= TRACE_DICT_LIMIT:
                items["..."] = f"{len(value) - TRACE_DICT_LIMIT} more keys"
                break
            items[str(key)] = _sanitize_trace_data(item, depth=depth + 1)
        return items
    if isinstance(value, (list, tuple, set)):
        seq = list(value)
        items = [_sanitize_trace_data(item, depth=depth + 1) for item in seq[:TRACE_LIST_LIMIT]]
        if len(seq) > TRACE_LIST_LIMIT:
            items.append(f"... {len(seq) - TRACE_LIST_LIMIT} more items")
        return items
    return _clip_text(repr(value), limit=160)


def _append_trace_event(
    trace_item: dict[str, Any],
    *,
    stage: str,
    status: str,
    message: str | None = None,
    data: Any = None,
) -> None:
    trajectory = trace_item.setdefault("trajectory", [])
    if len(trajectory) >= TRACE_EVENT_LIMIT:
        trace_item["trajectory_overflow"] = int(trace_item.get("trajectory_overflow", 0) or 0) + 1
        return

    event: dict[str, Any] = {
        "index": len(trajectory) + 1,
        "stage": str(stage or "runtime"),
        "status": str(status or "info"),
    }
    if message:
        event["message"] = _clip_text(message)
    if data not in (None, {}, [], ""):
        event["data"] = _sanitize_trace_data(data)
    trajectory.append(event)


def _format_trace_event_brief(event: dict[str, Any]) -> str:
    parts = [str(event.get("stage") or "unknown")]
    message = str(event.get("message") or "").strip()
    if message:
        parts.append(message)
    data = event.get("data")
    if isinstance(data, dict) and data:
        preview_items = list(data.items())[:4]
        preview = ", ".join(
            f"{key}={_clip_text(value, limit=80)}"
            for key, value in preview_items
        )
        if len(data) > len(preview_items):
            preview += f", ... {len(data) - len(preview_items)} more"
        parts.append(f"data[{preview}]")
    elif data not in (None, {}, [], ""):
        parts.append(f"data[{_clip_text(data, limit=120)}]")
    return " | ".join(parts)


def summarize_trace_attribution(trace_item: dict[str, Any]) -> dict[str, Any]:
    trajectory = list(trace_item.get("trajectory") or [])
    reported_events = [
        event
        for event in trajectory
        if str(event.get("status") or "") == "reported"
    ]
    data_events = [
        event
        for event in reported_events
        if event.get("data") not in (None, {}, [], "")
    ]

    def _events_for_group(group: frozenset[str], *, prefix: str | None = None) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for event in reported_events:
            stage = str(event.get("stage") or "")
            if stage in group:
                items.append(event)
                continue
            if prefix and stage.startswith(prefix):
                items.append(event)
        return items

    task_artifact_events = _events_for_group(TASK_ARTIFACT_TRACE_STAGES, prefix="artifact_")
    structure_events = _events_for_group(STRUCTURE_TRACE_STAGES, prefix="structure_")
    condition_events = _events_for_group(CONDITION_TRACE_STAGES, prefix="condition_")
    action_events = _events_for_group(ACTION_TRACE_STAGES, prefix="action_")
    action_events.extend(
        event
        for event in reported_events
        if str(event.get("stage") or "") in {"candidate_filtering", "mutation_emit"}
        and event not in action_events
    )

    task_artifact_data_events = [
        event
        for event in task_artifact_events
        if event.get("data") not in (None, {}, [], "")
    ]
    structure_data_events = [
        event
        for event in structure_events
        if event.get("data") not in (None, {}, [], "")
    ]
    condition_data_events = [
        event
        for event in condition_events
        if event.get("data") not in (None, {}, [], "")
    ]
    action_data_events = [
        event
        for event in action_events
        if event.get("data") not in (None, {}, [], "")
    ]
    input_overview = dict(trace_item.get("input_overview") or {})
    task_artifact_keys = {
        str(key).strip()
        for key in list(input_overview.get("task_artifact_keys") or [])
        if str(key).strip()
    }
    requires_task_artifact_evidence = bool(task_artifact_keys) or bool(input_overview.get("task_artifact_count"))
    requires_structure_evidence = "wild_type_structure" in task_artifact_keys
    issues: list[str] = []
    if len(reported_events) < TRAJECTORY_MIN_REPORTED_EVENTS:
        issues.append(
            "insufficient custom trajectory volume: "
            f"only {len(reported_events)} reported events"
        )
    if len(data_events) < TRAJECTORY_MIN_DATA_EVENTS:
        issues.append(
            "insufficient structured trajectory payloads: "
            f"only {len(data_events)} reported events carried data"
        )
    if requires_task_artifact_evidence:
        if not task_artifact_events:
            issues.append(
                "missing task artifact evidence: no trajectory event documented task artifact loading "
                "or extracted artifact features"
            )
        elif not task_artifact_data_events:
            issues.append(
                "weak task artifact evidence: task artifact trajectory events did not include derived feature data"
            )
    if requires_structure_evidence:
        if not structure_events:
            issues.append(
                "missing structure evidence: no trajectory event documented structure loading "
                "or extracted structure features"
            )
        elif not structure_data_events:
            issues.append(
                "weak structure evidence: structure trajectory events did not include derived feature data"
            )
    if not condition_events:
        issues.append(
            "missing condition evidence: no trajectory event documented computed signals "
            "or score assembly"
        )
    elif not condition_data_events:
        issues.append(
            "weak condition evidence: condition trajectory events did not include structured signal data"
        )
    if not action_events:
        issues.append(
            "missing action evidence: no trajectory event documented action-side reasoning "
            "such as filtering, scoring, guardrails, mutation choice, or no-op reasoning"
        )
    elif not action_data_events:
        issues.append(
            "weak action evidence: action trajectory events did not include structured decision data "
            "that explains mutation choices or why no mutation was emitted"
        )

    return {
        "reported_event_count": len(reported_events),
        "data_event_count": len(data_events),
        "task_artifact_stages": sorted({str(event.get("stage") or "") for event in task_artifact_events}),
        "structure_stages": sorted({str(event.get("stage") or "") for event in structure_events}),
        "condition_stages": sorted({str(event.get("stage") or "") for event in condition_events}),
        "action_stages": sorted({str(event.get("stage") or "") for event in action_events}),
        "task_artifact_evidence": [_format_trace_event_brief(event) for event in task_artifact_events[:3]],
        "structure_evidence": [_format_trace_event_brief(event) for event in structure_events[:3]],
        "condition_evidence": [_format_trace_event_brief(event) for event in condition_events[:3]],
        "action_evidence": [_format_trace_event_brief(event) for event in action_events[:3]],
        "issues": issues,
    }


def _write_mock_wild_type_pdb(pdb_path: Path, sequence: str, *, bfactor: float = 82.0) -> None:
    lines: list[str] = []
    atom_serial = 1
    for index, _aa in enumerate(sequence, start=1):
        x = float(index * 7)
        y = 0.0
        z = 0.0
        for atom_name, offset in (("N", -1.2), ("CA", 0.0), ("C", 1.2), ("O", 2.0)):
            lines.append(
                f"ATOM  {atom_serial:5d} {atom_name:>4} ALA A{index:4d}    "
                f"{x + offset:8.3f}{y:8.3f}{z:8.3f}  1.00{bfactor:6.2f}           {atom_name[0]}"
            )
            atom_serial += 1
    lines.append("TER")
    lines.append("END")
    pdb_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_block_trajectory_contract(
    selected_block: SelectedBlockNode,
    *,
    validation_cases: Any = None,
) -> dict[str, Any]:
    case_summaries: list[dict[str, Any]] = []
    normalized_cases = _normalize_validation_cases(validation_cases)
    with tempfile.TemporaryDirectory(prefix="KnowEvo-trace-check-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for case in normalized_cases:
            case_name = str(case["case_name"])
            sequence = str(case["sequence"])
            task_type = str(case["task_type"])
            allowed_mutation_types = resolve_allowed_mutation_types(task_type)
            task_artifacts: dict[str, Any] = {}
            if bool(case.get("with_structure")):
                pdb_path = tmp_root / f"{case_name}.pdb"
                _write_mock_wild_type_pdb(pdb_path, sequence)
                task_artifacts["wild_type_structure"] = {
                    "pdb_path": str(pdb_path),
                    "source": "trajectory_validation",
                    "sequence_hash": case_name,
                    "stability_score": 10.0,
                }
            input_data = {
                "sequence": sequence,
                "protein_data": {"id": case_name},
                "constraints": {
                    "protected_positions": [],
                    "max_mutations": 2,
                    "allowed_mutation_types": allowed_mutation_types,
                },
                "objective": {
                    "name": task_type,
                    "task_type": task_type,
                },
                "task_artifacts": task_artifacts,
            }
            strategy = _instantiate_strategy_block(selected_block)
            trace_item = _make_trace_item(
                strategy,
                input_data=input_data,
                sequence=sequence,
                constraints=input_data["constraints"],
            )
            _evaluate_condition(
                strategy,
                input_data,
                sequence=sequence,
                constraints=input_data["constraints"],
                trace_item=trace_item,
            )
            _execute_strategy_action(
                strategy,
                input_data,
                sequence=sequence,
                constraints=input_data["constraints"],
                allowed_mutation_types=set(allowed_mutation_types),
                max_mutations=2,
                trace_item=trace_item,
                mutations=[],
                seen_signatures={},
                collision_errors=[],
            )
            summary = summarize_trace_attribution(trace_item)
            case_summaries.append(
                {
                    "case_name": case_name,
                    "condition_score": float(trace_item.get("condition_score") or 0.0),
                    "reported_event_count": summary["reported_event_count"],
                    "issues": list(summary["issues"]),
                    "trace_summary": summary,
                }
            )

    ranked_cases = sorted(
        case_summaries,
        key=lambda item: (
            len(item["issues"]),
            -int(item["reported_event_count"]),
            -float(item["condition_score"]),
        ),
    )
    best_case = ranked_cases[0] if ranked_cases else None
    ok = bool(best_case) and not best_case["issues"]
    return {
        "ok": ok,
        "issues": list(best_case["issues"]) if best_case else ["trajectory validation did not execute"],
        "best_case": best_case,
        "evaluated_cases": ranked_cases,
    }


def _set_trace_error(
    trace_item: dict[str, Any],
    *,
    stage: str,
    error_text: str,
    exc: Exception | None = None,
    traceback_text: str | None = None,
    event_data: dict[str, Any] | None = None,
) -> None:
    error_type = type(exc).__name__ if exc is not None else None
    error_message = str(exc) if exc is not None else error_text
    error_traceback = _clip_multiline_text(traceback_text) if traceback_text else None

    if not trace_item.get("error"):
        trace_item["error"] = error_text
        trace_item["error_stage"] = stage
        trace_item["error_type"] = error_type
        trace_item["error_message"] = _clip_text(error_message)
        trace_item["error_traceback"] = error_traceback

    payload = dict(event_data or {})
    if error_traceback and "traceback" not in payload:
        payload["traceback"] = error_traceback
    _append_trace_event(
        trace_item,
        stage=stage,
        status="error",
        message=error_text,
        data=payload,
    )


def _resolve_task_artifacts(input_data: dict[str, Any]) -> dict[str, Any]:
    task_artifacts_raw = input_data.get("task_artifacts")
    task_artifacts = deepcopy(task_artifacts_raw) if isinstance(task_artifacts_raw, dict) else {}
    legacy_structure = input_data.get("wild_type_structure")
    if (
        "wild_type_structure" not in task_artifacts
        and isinstance(legacy_structure, dict)
        and _task_declares_structure_artifacts(input_data)
    ):
        warn_legacy_field_read(
            context="code_block_runtime._resolve_task_artifacts",
            field_name="wild_type_structure",
            replacement="task_artifacts['wild_type_structure']",
        )
        task_artifacts["wild_type_structure"] = deepcopy(legacy_structure)
    return task_artifacts


def _task_declares_structure_artifacts(input_data: dict[str, Any]) -> bool:
    objective = input_data.get("objective")
    if not isinstance(objective, dict):
        return False

    selectors = (
        objective.get("task_type"),
        objective.get("name"),
    )
    for selector in selectors:
        normalized = str(selector or "").strip().lower()
        if not normalized:
            continue
        if normalized == "rosetta":
            normalized = "stability"
        try:
            definition = get_task_definition(normalized)
        except ValueError:
            continue
        return definition.artifact_policy.declares_wild_type_structure
    return False


def _should_expose_legacy_structure_alias(input_data: dict[str, Any]) -> bool:
    objective = input_data.get("objective")
    if not isinstance(objective, dict):
        return False

    available_inputs = objective.get("available_inputs")
    if isinstance(available_inputs, (list, tuple, set)) and "wild_type_structure" in {
        str(item).strip() for item in available_inputs
    }:
        return True

    selectors = (
        objective.get("task_type"),
        objective.get("name"),
        objective.get("reward_backend"),
    )
    normalized = {str(item).strip().lower() for item in selectors if str(item or "").strip()}
    return bool({"stability", "rosetta"} & normalized)


def _resolve_block_visible_input_keys(input_data: dict[str, Any]) -> tuple[str, ...]:
    objective = input_data.get("objective")
    if isinstance(objective, dict):
        available_inputs = objective.get("available_inputs")
        if isinstance(available_inputs, (list, tuple)):
            resolved = tuple(
                str(key).strip()
                for key in available_inputs
                if str(key).strip() in BLOCK_VISIBLE_INPUT_KEY_SET
            )
            if resolved:
                return resolved
        task_type = str(objective.get("task_type") or objective.get("name") or "").strip().lower()
        if task_type:
            try:
                definition = get_task_definition(task_type)
            except ValueError:
                definition = None
            if definition is not None:
                resolved = tuple(
                    field.name for field in definition.visible_input_schema if field.name in BLOCK_VISIBLE_INPUT_KEY_SET
                )
                if resolved:
                    return resolved
    return BLOCK_VISIBLE_INPUT_KEYS


def _build_input_overview(
    input_data: dict[str, Any],
    *,
    sequence: str,
    constraints: dict[str, Any],
) -> dict[str, Any]:
    protein_data = input_data.get("protein_data")
    objective = input_data.get("objective")
    task_artifacts = _resolve_task_artifacts(input_data)
    visible_input_keys = _resolve_block_visible_input_keys(input_data)
    compatibility_aliases: list[str] = []
    if _should_expose_legacy_structure_alias(input_data) and isinstance(task_artifacts.get("wild_type_structure"), dict):
        compatibility_aliases.append("wild_type_structure")
    protected_positions = constraints.get("protected_positions") or []
    task_type = str((objective or {}).get("task_type") or "").strip()
    return {
        "sequence_length": len(sequence),
        "protein_data_keys": sorted(str(key) for key in (protein_data or {}).keys())[:TRACE_LIST_LIMIT]
        if isinstance(protein_data, dict)
        else [],
        "objective_keys": sorted(str(key) for key in (objective or {}).keys())[:TRACE_LIST_LIMIT]
        if isinstance(objective, dict)
        else [],
        "max_mutations": max(1, int(constraints.get("max_mutations", 1) or 1)),
        "allowed_mutation_types": resolve_allowed_mutation_types(
            task_type,
            constraints.get("allowed_mutation_types"),
        )[:TRACE_LIST_LIMIT],
        "protected_position_count": len(protected_positions)
        if isinstance(protected_positions, (list, tuple, set))
        else 0,
        "task_artifact_count": len(task_artifacts),
        "task_artifact_keys": sorted(str(key) for key in task_artifacts.keys())[:TRACE_LIST_LIMIT],
        "visible_input_keys": list(visible_input_keys),
        "compatibility_aliases": compatibility_aliases,
    }


def _bind_runtime_helpers(strategy: Any, trace_item: dict[str, Any]) -> None:
    def _record_trajectory(
        stage: str | None = None,
        message: str | None = None,
        data: Any = None,
        **kwargs: Any,
    ) -> None:
        payload = data
        if kwargs:
            merged: dict[str, Any] = {}
            if isinstance(payload, dict):
                merged.update(payload)
            elif payload not in (None, "", [], ()):
                merged["value"] = payload
            merged.update(kwargs)
            payload = merged
        _append_trace_event(
            trace_item,
            stage=str(stage or getattr(strategy, "_KnowEvo_runtime_stage", None) or "custom"),
            status="reported",
            message=message,
            data=payload,
        )

    strategy.record_trajectory = _record_trajectory
    strategy._record_trajectory = _record_trajectory
    strategy._KnowEvo_runtime_stage = "idle"


def _instantiate_strategy_block(selected_block: SelectedBlockNode) -> Any:
    module_name = (
        f"KnowEvo_strategy_runtime_{selected_block.block_id}_{selected_block.block_nid}_{uuid.uuid4().hex}"
    )
    module = types.ModuleType(module_name)
    exec(compile(selected_block.source, f"<runtime-block-{selected_block.block_id}-{selected_block.block_nid}>", "exec"), module.__dict__)
    strategy_cls = module.__dict__.get(selected_block.class_name)
    if not inspect.isclass(strategy_cls):
        raise ValueError(
            f"Unable to locate class {selected_block.class_name!r} in selected block "
            f"{selected_block.block_id}:{selected_block.block_nid}"
        )
    strategy = strategy_cls()
    strategy.block_id = int(selected_block.block_id)
    strategy.block_nid = str(selected_block.block_nid)
    strategy.selection_total = int(selected_block.selection_total or 0)
    strategy.selection_success = int(selected_block.selection_success or 0)
    mechanism = getattr(strategy, "mechanism", None)
    if not isinstance(mechanism, str) or not mechanism.strip():
        raise ValueError(
            f"Selected block {selected_block.class_name} must expose a non-empty mechanism string"
        )
    strategy.mechanism = mechanism.strip()
    return strategy


def _make_trace_item(
    strategy: Any,
    *,
    input_data: dict[str, Any],
    sequence: str,
    constraints: dict[str, Any],
) -> dict[str, Any]:
    return {
        "block_id": int(getattr(strategy, "block_id")),
        "block_nid": str(getattr(strategy, "block_nid")),
        "mechanism": str(getattr(strategy, "mechanism", "") or "").strip(),
        "condition_triggered": False,
        "condition_score": 0.0,
        "selected_for_execution": False,
        "forced_execution": False,
        "selection_reason": None,
        "acceptance_reason": None,
        "selection_rankings": [],
        "selection_total": int(getattr(strategy, "selection_total", 0) or 0),
        "selection_success": int(getattr(strategy, "selection_success", 0) or 0),
        "input_overview": _build_input_overview(
            input_data,
            sequence=sequence,
            constraints=constraints,
        ),
        "stage_timings_ms": {},
        "proposed_mutations": [],
        "accepted_mutations": [],
        "collision_errors": [],
        "dropped_due_to_limit": [],
        "error": None,
        "error_stage": None,
        "error_type": None,
        "error_message": None,
        "error_traceback": None,
        "trajectory": [],
        "trajectory_overflow": 0,
    }


def _normalize_accept_threshold(value: Any) -> float:
    try:
        threshold = float(value)
    except Exception as exc:  # pragma: no cover - defensive path
        raise TypeError(f"accept_threshold must be numeric, got {value!r}") from exc
    return max(0.0, min(1.0, threshold))


def _normalize_condition_score(
    value: Any,
    *,
    trace_item: dict[str, Any] | None = None,
) -> float:
    if isinstance(value, bool):
        raw_score = 1.0 if value else 0.0
    elif isinstance(value, (int, float)):
        raw_score = float(value)
    else:
        raise TypeError("condition() must return a bool or numeric fitness score")

    clipped_score = max(0.0, min(1.0, raw_score))
    if trace_item is not None and clipped_score != raw_score:
        _append_trace_event(
            trace_item,
            stage="condition_normalization",
            status="clamped",
            message="condition score was clamped into [0, 1]",
            data={"raw_score": raw_score, "clipped_score": clipped_score},
        )
    return clipped_score


def _strip_competitive_selection_metadata(trace_item: dict[str, Any]) -> None:
    trace_item.pop("selection_reason", None)
    trace_item.pop("selection_rankings", None)


def _evaluate_condition(
    strategy: Any,
    input_data: dict[str, Any],
    *,
    sequence: str,
    constraints: dict[str, Any],
    trace_item: dict[str, Any],
) -> float:
    _bind_runtime_helpers(strategy, trace_item)
    _append_trace_event(
        trace_item,
        stage="condition",
        status="start",
        data=trace_item["input_overview"],
    )

    condition_started_at = time.perf_counter()
    try:
        visible_input = _build_block_visible_input(
            input_data,
            sequence=sequence,
            constraints=constraints,
        )
        strategy._KnowEvo_runtime_stage = "condition"
        condition_score = _normalize_condition_score(
            strategy.condition(visible_input),
            trace_item=trace_item,
        )
    except Exception as exc:
        trace_item["stage_timings_ms"]["condition"] = round(
            (time.perf_counter() - condition_started_at) * 1000,
            3,
        )
        _set_trace_error(
            trace_item,
            stage="condition",
            error_text=f"condition_error: {type(exc).__name__}: {exc}",
            exc=exc,
            traceback_text=traceback.format_exc(),
        )
        return 0.0
    finally:
        strategy._KnowEvo_runtime_stage = "idle"

    trace_item["stage_timings_ms"]["condition"] = round(
        (time.perf_counter() - condition_started_at) * 1000,
        3,
    )
    _append_trace_event(
        trace_item,
        stage="condition",
        status="ok",
        data={"score": condition_score},
    )
    trace_item["condition_score"] = condition_score
    return condition_score


def screen_strategy_block(
    strategy: Any,
    input_data: dict[str, Any],
    *,
    accept_threshold: float = 0.5,
) -> dict[str, Any]:
    sequence = str(input_data.get("sequence", "") or "").strip().upper()
    constraints = input_data.get("constraints") or {}
    threshold = _normalize_accept_threshold(accept_threshold)
    trace_item = _make_trace_item(
        strategy,
        input_data=input_data,
        sequence=sequence,
        constraints=constraints,
    )
    condition_score = _evaluate_condition(
        strategy,
        input_data,
        sequence=sequence,
        constraints=constraints,
        trace_item=trace_item,
    )
    accepted = (not trace_item.get("error")) and condition_score >= threshold
    trace_item["condition_triggered"] = bool(accepted)
    if trace_item.get("error"):
        trace_item["acceptance_reason"] = "condition_error"
        _append_trace_event(
            trace_item,
            stage="acceptance",
            status="error",
            message="condition evaluation failed",
            data={"accept_threshold": threshold},
        )
    else:
        trace_item["acceptance_reason"] = (
            "accepted_by_threshold" if accepted else "rejected_below_threshold"
        )
        _append_trace_event(
            trace_item,
            stage="acceptance",
            status="accepted" if accepted else "rejected",
            message=trace_item["acceptance_reason"],
            data={
                "condition_score": condition_score,
                "accept_threshold": threshold,
            },
        )
    _strip_competitive_selection_metadata(trace_item)
    return {
        "accepted": accepted,
        "condition_score": condition_score,
        "trace": trace_item,
        "accept_threshold": threshold,
    }


def screen_selected_block(
    selected_block: SelectedBlockNode,
    input_data: dict[str, Any],
    *,
    accept_threshold: float = 0.5,
) -> dict[str, Any]:
    strategy = _instantiate_strategy_block(selected_block)
    return screen_strategy_block(
        strategy,
        input_data,
        accept_threshold=accept_threshold,
    )


def _execute_strategy_action(
    strategy: Any,
    input_data: dict[str, Any],
    *,
    sequence: str,
    constraints: dict[str, Any],
    allowed_mutation_types: set[str],
    max_mutations: int,
    trace_item: dict[str, Any],
    mutations: list[dict[str, Any]],
    seen_signatures: dict[tuple[Any, ...], dict[str, Any]],
    collision_errors: list[dict[str, Any]],
) -> None:
    block_id = int(getattr(strategy, "block_id"))
    block_nid = str(getattr(strategy, "block_nid"))
    mechanism = str(getattr(strategy, "mechanism", "") or "").strip()

    _append_trace_event(
        trace_item,
        stage="action",
        status="start",
        data={"condition_score": trace_item["condition_score"]},
    )
    action_started_at = time.perf_counter()
    try:
        visible_input = _build_block_visible_input(
            input_data,
            sequence=sequence,
            constraints=constraints,
        )
        strategy._KnowEvo_runtime_stage = "action"
        proposed_raw = strategy.action(visible_input, sequence)
        if proposed_raw is None:
            proposed_raw = []
        if not isinstance(proposed_raw, list):
            raise TypeError("action() must return list[dict] or []")
    except Exception as exc:
        trace_item["stage_timings_ms"]["action"] = round(
            (time.perf_counter() - action_started_at) * 1000,
            3,
        )
        _set_trace_error(
            trace_item,
            stage="action",
            error_text=f"action_error: {type(exc).__name__}: {exc}",
            exc=exc,
            traceback_text=traceback.format_exc(),
        )
        proposed_raw = []
    finally:
        strategy._KnowEvo_runtime_stage = "idle"

    trace_item["stage_timings_ms"]["action"] = round(
        (time.perf_counter() - action_started_at) * 1000,
        3,
    )
    _append_trace_event(
        trace_item,
        stage="action",
        status="ok" if not trace_item.get("error") else "partial",
        data={"returned_mutation_count": len(proposed_raw)},
    )

    for raw_mutation in proposed_raw:
        try:
            mutation = _normalize_scheduler_mutation(
                raw_mutation,
                block_id=block_id,
                block_nid=block_nid,
                mechanism=mechanism,
            )
        except Exception as exc:
            _set_trace_error(
                trace_item,
                stage="mutation_normalization",
                error_text=f"mutation_normalization_error: {type(exc).__name__}: {exc}",
                exc=exc,
                traceback_text=traceback.format_exc(),
                event_data={"raw_mutation": raw_mutation},
            )
            continue
        trace_item["proposed_mutations"].append(mutation)

        if mutation["type"] not in allowed_mutation_types:
            _set_trace_error(
                trace_item,
                stage="mutation_filter",
                error_text="unsupported_mutation_type: " + str(mutation["type"]),
                event_data={"mutation": mutation},
            )
            continue

        signature = _mutation_signature(mutation)
        if signature in seen_signatures:
            existing = seen_signatures[signature]
            collision = {
                "mutation": mutation,
                "kept_block_id": existing["block_id"],
                "kept_block_nid": existing["block_nid"],
                "dropped_block_id": block_id,
                "dropped_block_nid": block_nid,
                "reason": "duplicate_mutation",
            }
            collision_errors.append(collision)
            trace_item["collision_errors"].append(collision)
            _append_trace_event(
                trace_item,
                stage="collision",
                status="dropped",
                message="duplicate_mutation",
                data=collision,
            )
            continue

        if len(mutations) >= max_mutations:
            trace_item["dropped_due_to_limit"].append(mutation)
            _append_trace_event(
                trace_item,
                stage="mutation_limit",
                status="dropped",
                message="max_mutations_reached",
                data={"mutation": mutation, "max_mutations": max_mutations},
            )
            continue

        mutations.append(mutation)
        seen_signatures[signature] = {
            "block_id": block_id,
            "block_nid": block_nid,
        }
        trace_item["accepted_mutations"].append(mutation)
        _append_trace_event(
            trace_item,
            stage="mutation_accept",
            status="accepted",
            data={"mutation": mutation},
        )


def run_context_scheduler(
    strategies: list[Any],
    input_data: dict[str, Any],
    *,
    selected_block_nodes: list[dict[str, Any]],
    execution_mode: str = "competitive",
    accept_threshold: float = 0.5,
    require_threshold_acceptance: bool = False,
    execute_rejected_conditions: bool = False,
) -> dict[str, Any]:
    if execution_mode not in {"competitive", "threshold"}:
        raise ValueError(f"Unsupported execution_mode {execution_mode!r}")
    sequence = str(input_data.get("sequence", "") or "").strip().upper()
    constraints = input_data.get("constraints") or {}
    task_type = str((input_data.get("objective") or {}).get("task_type") or "").strip()
    allowed_mutation_types = set(
        resolve_allowed_mutation_types(task_type, constraints.get("allowed_mutation_types"))
    )
    max_mutations = max(1, int(constraints.get("max_mutations", 1) or 1))

    mutations: list[dict[str, Any]] = []
    activated_blocks: list[int] = []
    collision_errors: list[dict[str, Any]] = []
    block_execution_trace: list[dict[str, Any]] = []
    seen_signatures: dict[tuple[Any, ...], dict[str, Any]] = {}
    eligible_candidates: list[dict[str, Any]] = []

    if execution_mode == "threshold":
        if len(strategies) != 1:
            raise ValueError("threshold execution_mode expects exactly one strategy")
        threshold = _normalize_accept_threshold(accept_threshold)
        strategy = strategies[0]
        screening = screen_strategy_block(
            strategy,
            input_data,
            accept_threshold=threshold,
        )
        trace_item = screening["trace"]
        block_execution_trace.append(trace_item)
        if not screening["accepted"]:
            if require_threshold_acceptance and not trace_item.get("error"):
                _set_trace_error(
                    trace_item,
                    stage="acceptance",
                    error_text="condition_mismatch_error: trainer_screening_accepted_but_runtime_rejected",
                    event_data={
                        "condition_score": screening["condition_score"],
                        "accept_threshold": threshold,
                    },
                )
            if trace_item.get("error") or not execute_rejected_conditions:
                notes = (
                    f"Accepted 0 blocks by threshold {threshold:.2f}, kept 0 mutations, "
                    f"dropped {len(collision_errors)} collisions."
                )
                return {
                    "mutations": [],
                    "notes": notes,
                    "metadata": {
                        "activated_blocks": activated_blocks,
                        "selected_block_nodes": selected_block_nodes,
                        "collision_errors": collision_errors,
                        "block_execution_trace": block_execution_trace,
                        "referred_blocks": [],
                        "execution_mode": execution_mode,
                        "accept_threshold": threshold,
                        "execute_rejected_conditions": bool(execute_rejected_conditions),
                    },
                }
            trace_item["forced_execution"] = True
            trace_item["selected_for_execution"] = True
            _append_trace_event(
                trace_item,
                stage="forced_execution",
                status="start",
                message="condition rejected by threshold but action execution was forced for training feedback",
                data={
                    "condition_score": screening["condition_score"],
                    "accept_threshold": threshold,
                },
            )
        else:
            trace_item["selected_for_execution"] = True
        activated_blocks.append(int(getattr(strategy, "block_id")))
        _execute_strategy_action(
            strategy,
            input_data,
            sequence=sequence,
            constraints=constraints,
            allowed_mutation_types=allowed_mutation_types,
            max_mutations=max_mutations,
            trace_item=trace_item,
            mutations=mutations,
            seen_signatures=seen_signatures,
            collision_errors=collision_errors,
        )
        notes = (
            f"Executed {len(activated_blocks)} block by threshold {threshold:.2f}, kept {len(mutations)} mutations, "
            f"dropped {len(collision_errors)} collisions."
        )
        referred_blocks = sorted({int(mutation["block_id"]) for mutation in mutations if "block_id" in mutation})
        return {
            "mutations": mutations,
            "notes": notes,
            "metadata": {
                "activated_blocks": activated_blocks,
                "selected_block_nodes": selected_block_nodes,
                "collision_errors": collision_errors,
                "block_execution_trace": block_execution_trace,
                "referred_blocks": referred_blocks,
                "execution_mode": execution_mode,
                "accept_threshold": threshold,
                "execute_rejected_conditions": bool(execute_rejected_conditions),
            },
        }

    for strategy in strategies:
        trace_item = _make_trace_item(
            strategy,
            input_data=input_data,
            sequence=sequence,
            constraints=constraints,
        )
        trace_item["selection_reason"] = "not_eligible"
        condition_score = _evaluate_condition(
            strategy,
            input_data,
            sequence=sequence,
            constraints=constraints,
            trace_item=trace_item,
        )
        if trace_item.get("error"):
            block_execution_trace.append(trace_item)
            continue
        if condition_score > 0.0:
            eligible_candidates.append(
                {
                    "strategy": strategy,
                    "trace_item": trace_item,
                    "condition_score": condition_score,
                }
            )
        block_execution_trace.append(trace_item)

    selected_candidate = _select_candidate_block(eligible_candidates)
    if selected_candidate is not None:
        selection_rankings = list(selected_candidate.get("selection_rankings") or [])
        for candidate in eligible_candidates:
            candidate["trace_item"]["selection_rankings"] = selection_rankings
        strategy = selected_candidate["strategy"]
        trace_item = selected_candidate["trace_item"]
        block_id = int(getattr(strategy, "block_id"))
        block_nid = str(getattr(strategy, "block_nid"))
        mechanism = str(getattr(strategy, "mechanism", "") or "").strip()

        trace_item["condition_triggered"] = True
        trace_item["selected_for_execution"] = True
        trace_item["selection_reason"] = str(selected_candidate["selection_reason"])
        activated_blocks.append(block_id)
        _append_trace_event(
            trace_item,
            stage="selection",
            status="chosen",
            message=trace_item["selection_reason"],
            data={
                "condition_score": trace_item["condition_score"],
                "selection_rankings": selection_rankings,
            },
        )

        for candidate in eligible_candidates:
            if candidate is selected_candidate:
                continue
            if candidate["trace_item"]["selection_reason"] == "not_eligible":
                candidate["trace_item"]["selection_reason"] = "not_selected"
            _append_trace_event(
                candidate["trace_item"],
                stage="selection",
                status="skipped",
                message=str(candidate["trace_item"]["selection_reason"]),
                data={
                    "condition_score": candidate["trace_item"].get("condition_score"),
                    "selection_rankings": selection_rankings,
                },
            )

        _execute_strategy_action(
            strategy,
            input_data,
            sequence=sequence,
            constraints=constraints,
            allowed_mutation_types=allowed_mutation_types,
            max_mutations=max_mutations,
            trace_item=trace_item,
            mutations=mutations,
            seen_signatures=seen_signatures,
            collision_errors=collision_errors,
        )

    notes = (
        f"Activated {len(activated_blocks)} blocks, kept {len(mutations)} mutations, "
        f"dropped {len(collision_errors)} collisions."
    )
    referred_blocks = sorted({int(mutation["block_id"]) for mutation in mutations if "block_id" in mutation})
    return {
        "mutations": mutations,
        "notes": notes,
        "metadata": {
            "activated_blocks": activated_blocks,
            "selected_block_nodes": selected_block_nodes,
            "collision_errors": collision_errors,
            "block_execution_trace": block_execution_trace,
            "referred_blocks": referred_blocks,
            "execution_mode": execution_mode,
            "accept_threshold": _normalize_accept_threshold(accept_threshold),
            "execute_rejected_conditions": bool(execute_rejected_conditions),
        },
    }


def _build_block_visible_input(
    input_data: dict[str, Any],
    *,
    sequence: str,
    constraints: dict[str, Any],
) -> dict[str, Any]:
    protein_data = input_data.get("protein_data")
    objective = input_data.get("objective")
    task_artifacts = _resolve_task_artifacts(input_data)
    wild_type_structure = task_artifacts.get("wild_type_structure")
    visible_input = {
        "sequence": sequence,
        "protein_data": deepcopy(protein_data) if isinstance(protein_data, dict) else {},
        "constraints": deepcopy(constraints) if isinstance(constraints, dict) else {},
        "objective": deepcopy(objective) if isinstance(objective, dict) else {},
        "task_artifacts": deepcopy(task_artifacts),
    }
    filtered_visible_input = {
        key: deepcopy(visible_input.get(key))
        for key in _resolve_block_visible_input_keys(input_data)
        if key in visible_input
    }
    if _should_expose_legacy_structure_alias(input_data) and isinstance(wild_type_structure, dict):
        filtered_visible_input["wild_type_structure"] = deepcopy(wild_type_structure)
    return filtered_visible_input
def _select_candidate_block(eligible_candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not eligible_candidates:
        return None

    ranked = sorted(
        eligible_candidates,
        key=lambda item: (
            -float(item["condition_score"]),
            int(item["trace_item"].get("selection_total", 0)),
            int(item["trace_item"]["block_id"]),
        ),
    )
    selected = ranked[0]
    selection_reason = "highest_fitness"

    if len(ranked) > 1:
        top = ranked[0]
        second = ranked[1]
        top_total = int(top["trace_item"].get("selection_total", 0) or 0)
        second_total = int(second["trace_item"].get("selection_total", 0) or 0)
        if top_total >= second_total + BLOCK_OVERUSE_MARGIN:
            selected = second
            selection_reason = "usage_balanced_second_best"
            top["trace_item"]["selection_reason"] = "skipped_overused"

    selected["selection_reason"] = selection_reason
    selected["trace_item"]["selection_reason"] = selection_reason
    selection_rankings = [
        {
            "rank": index + 1,
            "block_id": int(item["trace_item"]["block_id"]),
            "block_nid": str(item["trace_item"]["block_nid"]),
            "condition_score": float(item["condition_score"]),
            "selection_total": int(item["trace_item"].get("selection_total", 0) or 0),
            "selection_success": int(item["trace_item"].get("selection_success", 0) or 0),
            "selection_reason": (
                selection_reason
                if item is selected
                else str(item["trace_item"].get("selection_reason") or "not_selected")
            ),
        }
        for index, item in enumerate(ranked)
    ]
    selected["selection_rankings"] = selection_rankings
    return selected


def _normalize_scheduler_mutation(
    mutation: dict[str, Any],
    *,
    block_id: int,
    block_nid: str,
    mechanism: str,
) -> dict[str, Any]:
    if not isinstance(mutation, dict):
        raise TypeError("Each mutation returned by action() must be a dict")

    mutation_type = mutation.get("type")
    parameters = mutation.get("parameters")
    if mutation_type not in DEFAULT_ALLOWED_MUTATION_TYPES:
        raise ValueError(f"Unsupported mutation type {mutation_type!r}")
    if not isinstance(parameters, dict):
        raise TypeError("Mutation parameters must be a dict")

    normalized = {
        **{key: value for key, value in mutation.items() if key not in {"type", "parameters", "block_id", "block_nid", "mechanism"}},
        "type": mutation_type,
        "parameters": dict(parameters),
        "block_id": int(block_id),
        "block_nid": str(block_nid),
        "mechanism": mechanism,
    }
    if mutation_type == "SUB":
        _require_keys(normalized["parameters"], "pos", "from", "to")
    elif mutation_type == "DEL":
        _require_keys(normalized["parameters"], "start", "end")
    elif mutation_type == "INS":
        _require_keys(normalized["parameters"], "pos", "seq")
    return normalized


def _mutation_signature(mutation: dict[str, Any]) -> tuple[Any, ...]:
    parameters = mutation.get("parameters") or {}
    mutation_type = mutation["type"]
    if mutation_type == "SUB":
        return (
            mutation_type,
            int(parameters["pos"]),
            str(parameters["from"]),
            str(parameters["to"]),
        )
    if mutation_type == "DEL":
        return (mutation_type, int(parameters["start"]), int(parameters["end"]))
    if mutation_type == "INS":
        return (mutation_type, int(parameters["pos"]), str(parameters["seq"]))
    raise ValueError(f"Unsupported mutation type {mutation_type!r}")


def _require_keys(parameters: dict[str, Any], *keys: str) -> None:
    for key in keys:
        if key not in parameters:
            raise ValueError(f"Missing required mutation parameter {key!r}")

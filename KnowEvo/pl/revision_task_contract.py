from __future__ import annotations

import ast
from copy import deepcopy
from pprint import pformat
from typing import Any, Iterable

from .task import ResolvedTaskBinding, resolve_task_binding


FORBIDDEN_RUNTIME_INPUT_KEYS = (
    "history",
    "hop_index",
    "stability_results",
    "energy_profile",
    "energy_feedback",
)

_DEFAULT_CASE_BY_TASK = {
    "stability": {"sequence": "AGSGTGNGQGGAAGSTGQ", "with_structure": True},
    "solubility": {"sequence": "ACDEFGHIK", "with_structure": False},
}

SKIPPED_TASK_WITHOUT_STRUCTURE_ARTIFACTS = "skipped_task_without_structure_artifacts"


class _ForbiddenRuntimeInputVisitor(ast.NodeVisitor):
    def __init__(self, *, forbidden_keys: tuple[str, ...]) -> None:
        self.forbidden_keys = set(str(item) for item in forbidden_keys)
        self.violations: dict[str, list[int]] = {}

    def visit_Call(self, node: ast.Call) -> None:
        key = None
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
            key = _literal_string(node.args[0])
        if key in self.forbidden_keys:
            self.violations.setdefault(str(key), []).append(getattr(node, "lineno", 0) or 0)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        key = _literal_string(node.slice)
        if key in self.forbidden_keys:
            self.violations.setdefault(str(key), []).append(getattr(node, "lineno", 0) or 0)
        self.generic_visit(node)


def _literal_string(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if hasattr(ast, "Index") and isinstance(node, ast.Index):  # pragma: no cover
        return _literal_string(node.value)
    return None


def _normalize_optional_selector(value: Any) -> str | None:
    normalized = str(value or "").strip()
    return normalized or None


def _objective_candidates(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for root in (
        payload,
        payload.get("evaluation"),
        payload.get("task_evaluation"),
        payload.get("visible_input"),
        payload.get("generator_input"),
        payload.get("visible_input_summary"),
    ):
        if not isinstance(root, dict):
            continue
        objective = root.get("objective")
        if isinstance(objective, dict):
            candidates.append(objective)
        if root is payload:
            candidates.append(root)
    return candidates


def _selectors_from_payload(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    task_type: str | None = None
    reward_backend: str | None = None
    for objective in _objective_candidates(payload):
        if task_type is None:
            for key in ("task_type", "task", "name", "objective"):
                task_type = _normalize_optional_selector(objective.get(key))
                if task_type:
                    break
        if reward_backend is None:
            for key in ("reward_backend", "backend", "name"):
                reward_backend = _normalize_optional_selector(objective.get(key))
                if reward_backend:
                    break
        if task_type or reward_backend:
            break
    return task_type, reward_backend


def resolve_revision_task_binding(*payload_groups: Iterable[dict[str, Any]]) -> ResolvedTaskBinding:
    for payload_group in payload_groups:
        for payload in payload_group:
            if not isinstance(payload, dict):
                continue
            task_type, reward_backend = _selectors_from_payload(payload)
            if task_type or reward_backend:
                return resolve_task_binding(task_type=task_type, reward_backend=reward_backend)
    return resolve_task_binding(task_type="stability", reward_backend="rosetta")


def resolve_payload_task_binding(payload: dict[str, Any]) -> ResolvedTaskBinding:
    return resolve_revision_task_binding([payload])


def task_allows_structure_artifact(binding: ResolvedTaskBinding) -> bool:
    return binding.task_definition.artifact_policy.declares_wild_type_structure


def _workspace_root_visible_input(payload: dict[str, Any]) -> dict[str, Any]:
    existing_visible_input = payload.get("visible_input")
    if isinstance(existing_visible_input, dict):
        return deepcopy(existing_visible_input)

    generator_input = payload.get("generator_input")
    if not isinstance(generator_input, dict):
        generator_input = {}

    constraints = generator_input.get("constraints")
    objective = generator_input.get("objective")
    protein_data = generator_input.get("protein_data")
    sequence = generator_input.get("sequence")

    if not isinstance(constraints, dict):
        constraints = {}
    if not isinstance(objective, dict):
        objective = {}
    if not isinstance(protein_data, dict):
        protein_data = payload.get("protein_data")
        if not isinstance(protein_data, dict):
            protein_data = {}
    if not isinstance(sequence, str):
        sequence = payload.get("seq")
    if not isinstance(sequence, str):
        sequence = ""

    return {
        "sequence": sequence,
        "constraints": deepcopy(constraints),
        "objective": deepcopy(objective),
        "protein_data": deepcopy(protein_data),
    }


def build_workspace_visible_input_payload(
    *,
    payload: dict[str, Any],
    binding: ResolvedTaskBinding,
    structure_relpath: str | None,
) -> dict[str, Any]:
    visible_input = _workspace_root_visible_input(payload)

    task_artifacts_raw = visible_input.get("task_artifacts")
    task_artifacts = deepcopy(task_artifacts_raw) if isinstance(task_artifacts_raw, dict) else {}

    generator_input = payload.get("generator_input")
    if not task_artifacts and isinstance(generator_input, dict):
        generator_task_artifacts = generator_input.get("task_artifacts")
        if isinstance(generator_task_artifacts, dict):
            task_artifacts = deepcopy(generator_task_artifacts)

    legacy_structure = visible_input.get("wild_type_structure")
    if not isinstance(legacy_structure, dict) and isinstance(generator_input, dict):
        candidate_structure = generator_input.get("wild_type_structure")
        if isinstance(candidate_structure, dict):
            legacy_structure = deepcopy(candidate_structure)

    if task_allows_structure_artifact(binding):
        if "wild_type_structure" not in task_artifacts and isinstance(legacy_structure, dict):
            task_artifacts["wild_type_structure"] = deepcopy(legacy_structure)
        structure_payload = task_artifacts.get("wild_type_structure")
        if isinstance(structure_payload, dict):
            if structure_relpath:
                structure_payload["pdb_path"] = structure_relpath
            else:
                structure_payload.pop("pdb_path", None)
            task_artifacts["wild_type_structure"] = structure_payload
    else:
        task_artifacts.pop("wild_type_structure", None)

    visible_input["task_artifacts"] = task_artifacts

    if task_allows_structure_artifact(binding) and isinstance(task_artifacts.get("wild_type_structure"), dict):
        visible_input["wild_type_structure"] = deepcopy(task_artifacts["wild_type_structure"])
    else:
        visible_input.pop("wild_type_structure", None)

    return visible_input


def build_task_artifact_summary(visible_input: dict[str, Any]) -> dict[str, Any]:
    task_artifacts_raw = visible_input.get("task_artifacts")
    task_artifacts = deepcopy(task_artifacts_raw) if isinstance(task_artifacts_raw, dict) else {}
    summary: dict[str, Any] = {
        "count": len(task_artifacts),
        "keys": sorted(str(key) for key in task_artifacts.keys()),
    }
    structure = task_artifacts.get("wild_type_structure")
    if isinstance(structure, dict):
        summary["wild_type_structure"] = {
            "structure_available": bool(structure.get("structure_available") or structure.get("pdb_path")),
            "source": structure.get("source"),
            "sequence_hash": structure.get("sequence_hash"),
            "stability_score": structure.get("stability_score"),
            "workspace_pdb_available": bool(structure.get("pdb_path")),
        }
    return summary


def scrub_workspace_payload_for_task(
    payload: dict[str, Any],
    *,
    binding: ResolvedTaskBinding,
) -> str:
    if task_allows_structure_artifact(binding):
        return "structure_allowed"

    for field_name in ("visible_input", "generator_input"):
        root = payload.get(field_name)
        if not isinstance(root, dict):
            continue
        root.pop("wild_type_structure", None)
        task_artifacts = root.get("task_artifacts")
        if isinstance(task_artifacts, dict):
            task_artifacts.pop("wild_type_structure", None)

    structure_artifact = payload.get("structure_artifact")
    if isinstance(structure_artifact, dict):
        structure_artifact["available"] = False
        structure_artifact["status"] = SKIPPED_TASK_WITHOUT_STRUCTURE_ARTIFACTS
        structure_artifact["cache_path"] = ""
    return SKIPPED_TASK_WITHOUT_STRUCTURE_ARTIFACTS


def scrub_workspace_structure_paths(payload: dict[str, Any]) -> None:
    for field_name in ("visible_input", "generator_input"):
        root = payload.get(field_name)
        if not isinstance(root, dict):
            continue
        structure = root.get("wild_type_structure")
        if isinstance(structure, dict):
            structure.pop("pdb_path", None)
        task_artifacts = root.get("task_artifacts")
        if not isinstance(task_artifacts, dict):
            continue
        task_structure = task_artifacts.get("wild_type_structure")
        if isinstance(task_structure, dict):
            task_structure.pop("pdb_path", None)


def build_runtime_contract_payload(*, class_name: str, binding: ResolvedTaskBinding) -> dict[str, Any]:
    required_task_artifacts: list[str] = []
    if binding.task_definition.artifact_policy.declares_required_wild_type_structure:
        required_task_artifacts.append("wild_type_structure")
    return {
        "task_type": binding.task_type,
        "reward_backend": binding.reward_backend,
        "expected_class_name": class_name,
        "output_file": "output/revised_block.py",
        "condition_threshold": 0.5,
        "condition_contract": {
            "deterministic": True,
            "range": [0.0, 1.0],
            "task_type": binding.task_type,
            "structure_input_policy": binding.task_definition.artifact_policy.structure_input,
            "required_task_artifacts": required_task_artifacts,
        },
        "action_contract": {
            "deterministic": True,
            "must_respect_constraints": [
                "protected_positions",
                "allowed_mutation_types",
                "max_mutations",
            ],
            "must_not_define_generate_mutations": True,
        },
        "visible_info_keys": [field.name for field in binding.task_definition.visible_input_schema],
        "forbidden_runtime_inputs": list(FORBIDDEN_RUNTIME_INPUT_KEYS),
        "self_check_cases": build_self_check_validation_cases(binding),
    }


def build_runtime_contract_source(*, class_name: str, binding: ResolvedTaskBinding) -> str:
    payload = build_runtime_contract_payload(class_name=class_name, binding=binding)
    return f"RUNTIME_CONTRACT = {pformat(payload, sort_dicts=False)}\n"


def inspect_block_runtime_contract_source(
    source: str,
    *,
    forbidden_keys: tuple[str, ...] = FORBIDDEN_RUNTIME_INPUT_KEYS,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": True,
        "issues": [],
        "forbidden_runtime_inputs": [],
        "violations": {},
    }
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as exc:
        line = int(getattr(exc, "lineno", 0) or 0)
        detail = str(exc.msg or exc).strip()
        issue = f"source parse error: SyntaxError: {detail}"
        if line > 0:
            issue += f" (line {line})"
        result["ok"] = False
        result["issues"] = [issue]
        return result

    visitor = _ForbiddenRuntimeInputVisitor(forbidden_keys=tuple(str(item) for item in forbidden_keys))
    visitor.visit(tree)
    if visitor.violations:
        details = ", ".join(
            f"{key} (line {min(lines)})"
            for key, lines in sorted(visitor.violations.items())
        )
        result["ok"] = False
        result["issues"] = ["forbidden hidden runtime inputs: " + details]
        result["forbidden_runtime_inputs"] = sorted(visitor.violations)
        result["violations"] = {
            key: sorted(int(line) for line in lines if int(line) > 0)
            for key, lines in sorted(visitor.violations.items())
        }
    return result


def build_self_check_validation_cases(binding: ResolvedTaskBinding) -> list[dict[str, Any]]:
    cases = list(binding.task_definition.self_check_cases)
    if not cases:
        default_case = dict(_DEFAULT_CASE_BY_TASK.get(binding.task_type) or {"sequence": "ACDEFGHIK", "with_structure": False})
        return [
            {
                "case_id": f"{binding.task_type}-default",
                "case_name": f"{binding.task_type}-default",
                "task_type": binding.task_type,
                "sequence": default_case["sequence"],
                "with_structure": bool(default_case["with_structure"]),
                "required_artifacts": ["wild_type_structure"] if default_case["with_structure"] else [],
                "expected_signals": [],
            }
        ]

    normalized: list[dict[str, Any]] = []
    for case in cases:
        case_metadata = dict(case.metadata or {})
        default_case = dict(_DEFAULT_CASE_BY_TASK.get(binding.task_type) or {"sequence": "ACDEFGHIK", "with_structure": False})
        with_structure = bool(
            case_metadata.get("with_structure")
            or ("wild_type_structure" in case.required_artifacts)
            or default_case["with_structure"]
        )
        normalized.append(
            {
                "case_id": case.case_id,
                "case_name": case.case_id,
                "task_type": binding.task_type,
                "sequence": str(case_metadata.get("sequence") or default_case["sequence"]),
                "with_structure": with_structure,
                "required_artifacts": list(case.required_artifacts or (["wild_type_structure"] if with_structure else [])),
                "expected_signals": list(case.expected_signals or ()),
                "description": case.description,
            }
        )
    return normalized


def build_task_prompt_guidance(binding: ResolvedTaskBinding) -> tuple[str, ...]:
    if task_allows_structure_artifact(binding):
        return (
            f"Task-specific guidance: `{binding.task_type}` may expose structure artifacts under `task_artifacts`.",
            "Use structure-aware reasoning only when those task artifacts are present and relevant.",
        )
    return (
        f"Task-specific guidance: `{binding.task_type}` does not expose structure artifacts by contract.",
        "Do not invent structure-based reasoning or placeholder structure assumptions.",
    )

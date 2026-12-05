"""First-class task contracts for task-owned runtime semantics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


StructureInputPolicy = Literal["none", "optional", "required"]


def _require_non_empty_string(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_schema_entries(
    values: tuple["TaskSchemaField", ...],
    *,
    field_name: str,
) -> None:
    if not isinstance(values, tuple):
        raise ValueError(f"{field_name} must be a tuple")
    if any(not isinstance(item, TaskSchemaField) for item in values):
        raise ValueError(f"{field_name} entries must be TaskSchemaField")


def _require_self_check_entries(
    values: tuple["TaskSelfCheckCase", ...],
    *,
    field_name: str,
) -> None:
    if not isinstance(values, tuple):
        raise ValueError(f"{field_name} must be a tuple")
    if any(not isinstance(item, TaskSelfCheckCase) for item in values):
        raise ValueError(f"{field_name} entries must be TaskSelfCheckCase")


@dataclass(frozen=True)
class TaskSchemaField:
    """Schema field metadata used by task-owned visible/evaluation/workspace contracts."""

    name: str
    value_type: str
    required: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_string(self.name, "name")
        _require_non_empty_string(self.value_type, "value_type")
        if not isinstance(self.required, bool):
            raise ValueError("required must be a bool")
        if not isinstance(self.description, str):
            raise ValueError("description must be a string")


@dataclass(frozen=True)
class TaskSelfCheckCase:
    """Task-owned self-check case definition for runtime contract validation."""

    case_id: str
    description: str
    required_artifacts: tuple[str, ...] = ()
    expected_signals: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty_string(self.case_id, "case_id")
        if not isinstance(self.description, str):
            raise ValueError("description must be a string")
        if not isinstance(self.required_artifacts, tuple):
            raise ValueError("required_artifacts must be a tuple")
        if any(not isinstance(item, str) or not item.strip() for item in self.required_artifacts):
            raise ValueError("required_artifacts must contain non-empty strings")
        if not isinstance(self.expected_signals, tuple):
            raise ValueError("expected_signals must be a tuple")
        if any(not isinstance(item, str) or not item.strip() for item in self.expected_signals):
            raise ValueError("expected_signals must contain non-empty strings")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be a dict")


@dataclass(frozen=True)
class TaskArtifactPolicy:
    """Task-owned artifact policy, independent from backend capability metadata."""

    structure_input: StructureInputPolicy = "none"

    def __post_init__(self) -> None:
        if self.structure_input not in {"none", "optional", "required"}:
            raise ValueError(
                "structure_input must be one of: 'none', 'optional', 'required'"
            )

    @property
    def declares_wild_type_structure(self) -> bool:
        return self.structure_input in {"optional", "required"}

    @property
    def declares_required_wild_type_structure(self) -> bool:
        return self.structure_input == "required"

    def allows_wild_type_structure(self, capability: Any) -> bool:
        return bool(self.declares_wild_type_structure and getattr(capability, "supports_structure", False))

    def requires_wild_type_structure(self, capability: Any) -> bool:
        return bool(self.declares_required_wild_type_structure and getattr(capability, "supports_structure", False))

    def validate_backend_capability(self, capability: Any) -> None:
        if self.declares_required_wild_type_structure and not bool(
            getattr(capability, "supports_structure", False)
        ):
            raise ValueError(
                "Task artifact policy requires wild-type structure support, "
                f"but backend {getattr(capability, 'name', '<unknown>')} does not support structure."
            )


@dataclass(frozen=True)
class TaskDefinition:
    """Top-level task contract used by runtime binding and objective construction."""

    task_type: str
    default_reward_backend: str
    allowed_reward_backends: tuple[str, ...]
    artifact_policy: TaskArtifactPolicy
    visible_input_schema: tuple[TaskSchemaField, ...]
    evaluation_schema: tuple[TaskSchemaField, ...]
    workspace_schema: tuple[TaskSchemaField, ...]
    supports_prompt_mutation_generation: bool = False
    self_check_cases: tuple[TaskSelfCheckCase, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_string(self.task_type, "task_type")
        _require_non_empty_string(self.default_reward_backend, "default_reward_backend")
        if not isinstance(self.allowed_reward_backends, tuple):
            raise ValueError("allowed_reward_backends must be a tuple")
        if any(not isinstance(item, str) or not item.strip() for item in self.allowed_reward_backends):
            raise ValueError("allowed_reward_backends must contain non-empty strings")
        if self.default_reward_backend not in self.allowed_reward_backends:
            raise ValueError("default_reward_backend must be included in allowed_reward_backends")
        if not isinstance(self.artifact_policy, TaskArtifactPolicy):
            raise ValueError("artifact_policy must be TaskArtifactPolicy")
        _require_schema_entries(self.visible_input_schema, field_name="visible_input_schema")
        _require_schema_entries(self.evaluation_schema, field_name="evaluation_schema")
        _require_schema_entries(self.workspace_schema, field_name="workspace_schema")
        if not isinstance(self.supports_prompt_mutation_generation, bool):
            raise ValueError("supports_prompt_mutation_generation must be a bool")
        _require_self_check_entries(self.self_check_cases, field_name="self_check_cases")

    def supports_backend(self, reward_backend: str) -> bool:
        return reward_backend in self.allowed_reward_backends

    def validate_backend_binding(self, reward_backend: str) -> None:
        if not self.supports_backend(reward_backend):
            raise ValueError(
                f"Task {self.task_type} is not compatible with reward_backend {reward_backend} under "
                "explicit task/backend binding rules. "
                f"Allowed backends: {list(self.allowed_reward_backends)}."
            )

    def validate_backend_capability(self, capability: Any) -> None:
        self.validate_backend_binding(str(getattr(capability, "name", "") or ""))
        self.artifact_policy.validate_backend_capability(capability)

    def resolve_available_inputs(self, capability: Any) -> list[str]:
        del capability
        return [field.name for field in self.visible_input_schema]

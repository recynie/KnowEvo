"""Registry for task definitions and explicit task/backend binding rules."""

from __future__ import annotations

from .contracts import TaskArtifactPolicy, TaskDefinition, TaskSchemaField, TaskSelfCheckCase

_TASK_TO_SELECTOR = {
    "stability": "stability",
    "solubility": "solubility",
}

_BACKEND_ALIASES = {
    "stability": "rosetta",
    "rosetta": "rosetta",
    "solubility": "saprot",
    "saprot": "saprot",
}

_DEFAULT_TASK_BY_BACKEND = {
    "rosetta": "stability",
    "saprot": "solubility",
}


def _visible_schema(*, with_structure: bool) -> tuple[TaskSchemaField, ...]:
    del with_structure
    fields = [
        TaskSchemaField(name="sequence", value_type="string", required=True, description="Candidate sequence."),
        TaskSchemaField(
            name="protein_data",
            value_type="object",
            required=True,
            description="Task-relevant protein context and metadata.",
        ),
        TaskSchemaField(
            name="constraints",
            value_type="object",
            required=False,
            description="Optional runtime constraints for generation/scoring.",
        ),
        TaskSchemaField(
            name="objective",
            value_type="object",
            required=False,
            description="Resolved task objective and success semantics.",
        ),
        TaskSchemaField(
            name="task_artifacts",
            value_type="object",
            required=False,
            description="Task-owned artifact bundle exposed through the canonical artifact container.",
        ),
    ]
    return tuple(fields)


def _evaluation_schema(*, score_key: str) -> tuple[TaskSchemaField, ...]:
    return (
        TaskSchemaField(name="valid", value_type="bool", required=True, description="Task evaluation validity."),
        TaskSchemaField(name="success", value_type="bool", required=True, description="Task success flag."),
        TaskSchemaField(name="summary", value_type="string", required=True, description="Task-level summary."),
        TaskSchemaField(
            name="normalized_score_gain",
            value_type="float",
            required=True,
            description="Positive when candidate is improved for this task.",
        ),
        TaskSchemaField(
            name=score_key,
            value_type="float",
            required=False,
            description="Primary task-specific score payload key.",
        ),
        TaskSchemaField(
            name="feedback_items",
            value_type="array",
            required=True,
            description="Task-specific feedback breakdown.",
        ),
        TaskSchemaField(name="error", value_type="string", required=False, description="Error for invalid results."),
    )


def _workspace_schema(*, with_structure_artifacts: bool) -> tuple[TaskSchemaField, ...]:
    base = [
        TaskSchemaField(
            name="evaluation",
            value_type="object",
            required=True,
            description="Canonical task evaluation payload.",
        ),
        TaskSchemaField(
            name="backend_state",
            value_type="object",
            required=True,
            description="Provider/backend runtime provenance.",
        ),
    ]
    if with_structure_artifacts:
        base.append(
            TaskSchemaField(
                name="structure_artifacts",
                value_type="object",
                required=False,
                description="Task-exported structure evidence artifacts.",
            )
        )
    return tuple(base)


_TASK_DEFINITIONS = {
    "stability": TaskDefinition(
        task_type="stability",
        default_reward_backend="rosetta",
        allowed_reward_backends=("rosetta",),
        artifact_policy=TaskArtifactPolicy(structure_input="optional"),
        visible_input_schema=_visible_schema(with_structure=True),
        evaluation_schema=_evaluation_schema(score_key="stability_score"),
        workspace_schema=_workspace_schema(with_structure_artifacts=True),
        supports_prompt_mutation_generation=False,
        self_check_cases=(
            TaskSelfCheckCase(
                case_id="stability-improvement-direction",
                description="Lower stability score should map to positive normalized gain.",
                required_artifacts=("evaluation",),
                expected_signals=("success=true when candidate score is lower",),
                metadata={"sequence": "AGSGTGNGQGGAAGSTGQ", "with_structure": True},
            ),
        ),
    ),
    "solubility": TaskDefinition(
        task_type="solubility",
        default_reward_backend="saprot",
        allowed_reward_backends=("saprot",),
        artifact_policy=TaskArtifactPolicy(structure_input="none"),
        visible_input_schema=_visible_schema(with_structure=False),
        evaluation_schema=_evaluation_schema(score_key="solubility_score"),
        workspace_schema=_workspace_schema(with_structure_artifacts=False),
        supports_prompt_mutation_generation=False,
        self_check_cases=(
            TaskSelfCheckCase(
                case_id="solubility-maximization-direction",
                description="Higher solubility score should map to positive normalized gain.",
                required_artifacts=("evaluation",),
                expected_signals=("success=true when candidate score is higher",),
                metadata={"sequence": "ACDEFGHIK", "with_structure": False},
            ),
        ),
    ),
}


def normalize_task_type(value: str | None) -> str:
    normalized = str(value or "").strip().lower()
    if not normalized:
        raise ValueError("task_type selector must be a non-empty string")
    if normalized not in _TASK_TO_SELECTOR:
        raise ValueError(
            f"Unsupported task_type selector: {value}. Supported selectors: {sorted(_TASK_TO_SELECTOR)}"
        )
    return normalized


def normalize_reward_backend_name(value: str | None) -> str:
    normalized = str(value or "").strip().lower()
    if not normalized:
        raise ValueError("reward_backend selector must be a non-empty string")
    if normalized not in _BACKEND_ALIASES:
        supported = sorted(set(_BACKEND_ALIASES.values()))
        raise ValueError(
            f"Unsupported reward_backend selector: {value}. Supported selectors: {supported}"
        )
    return _BACKEND_ALIASES[normalized]


def get_task_definition(task_type: str) -> TaskDefinition:
    normalized = normalize_task_type(task_type)
    return _TASK_DEFINITIONS[normalized]


def create_task_definition(task_type: str) -> TaskDefinition:
    return get_task_definition(task_type)


def default_backend_for_task(task_type: str) -> str:
    return get_task_definition(task_type).default_reward_backend


def default_task_for_backend(reward_backend: str) -> str:
    canonical_backend = normalize_reward_backend_name(reward_backend)
    if canonical_backend not in _DEFAULT_TASK_BY_BACKEND:
        raise ValueError(f"No task_type is registered for backend {reward_backend}")
    return _DEFAULT_TASK_BY_BACKEND[canonical_backend]

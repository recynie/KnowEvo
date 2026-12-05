"""Task-definition contracts and runtime binding helpers."""

from .contracts import (
    TaskArtifactPolicy,
    TaskDefinition,
    TaskSchemaField,
    TaskSelfCheckCase,
)
from .registry import (
    create_task_definition,
    default_backend_for_task,
    default_task_for_backend,
    get_task_definition,
    normalize_reward_backend_name,
    normalize_task_type,
)
from .runtime import (
    ResolvedTaskBinding,
    apply_resolved_task_backend_selection,
    apply_resolved_task_binding,
    resolve_configured_task_backend_selection,
    resolve_configured_task_binding,
    resolve_task_backend_selection,
    resolve_task_binding,
)

__all__ = [
    "ResolvedTaskBinding",
    "TaskArtifactPolicy",
    "TaskDefinition",
    "TaskSchemaField",
    "TaskSelfCheckCase",
    "apply_resolved_task_backend_selection",
    "apply_resolved_task_binding",
    "create_task_definition",
    "default_backend_for_task",
    "default_task_for_backend",
    "get_task_definition",
    "normalize_reward_backend_name",
    "normalize_task_type",
    "resolve_configured_task_backend_selection",
    "resolve_configured_task_binding",
    "resolve_task_backend_selection",
    "resolve_task_binding",
]

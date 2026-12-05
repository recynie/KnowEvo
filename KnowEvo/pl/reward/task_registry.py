"""Task type normalization and adapter registry."""

from __future__ import annotations

from KnowEvo.pl.task.contracts import TaskDefinition
from KnowEvo.pl.task.registry import (
    default_backend_for_task as _default_backend_for_task,
    default_task_for_backend as _default_task_for_backend,
    get_task_definition,
    normalize_reward_backend_name as _normalize_reward_backend_name,
    normalize_task_type as _normalize_task_type,
)

from .task_adapters import (
    SolubilityTaskAdapter,
    StabilityTaskAdapter,
)


def normalize_task_type(value: str | None) -> str:
    return _normalize_task_type(value)


def normalize_reward_backend_name(value: str | None) -> str:
    return _normalize_reward_backend_name(value)


def default_backend_for_task(task_type: str) -> str:
    return _default_backend_for_task(task_type)


def default_task_for_backend(reward_backend: str) -> str:
    return _default_task_for_backend(reward_backend)


def create_task_adapter(
    task_type: str,
    *,
    task_definition: TaskDefinition | None = None,
):
    normalized = normalize_task_type(task_type)
    if normalized == "stability":
        adapter = StabilityTaskAdapter()
    elif normalized == "solubility":
        adapter = SolubilityTaskAdapter()
    else:
        raise ValueError(f"Unsupported task_type selector: {task_type}")

    resolved_task_definition = task_definition or get_task_definition(normalized)
    adapter.bind_task_definition(resolved_task_definition)
    return adapter


def get_registered_task_definition(task_type: str) -> TaskDefinition:
    """Return the registered TaskDefinition for `task_type`."""
    return get_task_definition(task_type)

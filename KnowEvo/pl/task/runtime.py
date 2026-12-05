"""Task/runtime selection helpers built on first-class task contracts."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping, MutableMapping

from .contracts import TaskDefinition
from .registry import (
    default_backend_for_task,
    default_task_for_backend,
    get_task_definition,
    normalize_reward_backend_name,
    normalize_task_type,
)


@dataclass(frozen=True)
class ResolvedTaskBinding:
    """Resolved task/backend binding including task-owned contract definition."""

    task_type: str
    reward_backend: str
    task_definition: TaskDefinition


def _normalize_optional_selector(value: Any) -> str | None:
    normalized = str(value or "").strip()
    return normalized or None


def resolve_task_binding(
    *,
    task_type: str | None,
    reward_backend: str | None,
) -> ResolvedTaskBinding:
    if task_type is None and reward_backend is None:
        raise ValueError("task_type or reward_backend must be provided")

    resolved_task_type = (
        normalize_task_type(task_type)
        if task_type is not None
        else default_task_for_backend(str(reward_backend))
    )
    resolved_backend = (
        normalize_reward_backend_name(reward_backend)
        if reward_backend is not None
        else default_backend_for_task(resolved_task_type)
    )

    task_definition = get_task_definition(resolved_task_type)
    task_definition.validate_backend_binding(resolved_backend)
    return ResolvedTaskBinding(
        task_type=resolved_task_type,
        reward_backend=resolved_backend,
        task_definition=task_definition,
    )


def resolve_task_backend_selection(
    *,
    task_type: str | None,
    reward_backend: str | None,
) -> tuple[str, str]:
    binding = resolve_task_binding(task_type=task_type, reward_backend=reward_backend)
    return binding.task_type, binding.reward_backend


def resolve_configured_task_backend_selection(
    *,
    reward_config: Mapping[str, Any] | None,
    env: Mapping[str, str] | None = None,
    default_reward_backend: str = "stability",
) -> tuple[str | None, str]:
    env_mapping = env if env is not None else os.environ
    configured_reward = dict(reward_config or {})

    task_selector = _normalize_optional_selector(env_mapping.get("TASK_TYPE")) or _normalize_optional_selector(
        configured_reward.get("task_type")
    )
    resolved_task_type = normalize_task_type(task_selector) if task_selector is not None else None

    backend_selector = (
        _normalize_optional_selector(env_mapping.get("REWARD_BACKEND"))
        or _normalize_optional_selector(configured_reward.get("reward_backend"))
    )
    if backend_selector is not None:
        resolved_backend = normalize_reward_backend_name(backend_selector)
    elif resolved_task_type is not None:
        resolved_backend = default_backend_for_task(resolved_task_type)
    else:
        resolved_backend = normalize_reward_backend_name(
            _normalize_optional_selector(configured_reward.get("reward_backend_default"))
            or default_reward_backend
        )

    return resolved_task_type, resolved_backend


def resolve_configured_task_binding(
    *,
    reward_config: Mapping[str, Any] | None,
    env: Mapping[str, str] | None = None,
    default_reward_backend: str = "stability",
) -> ResolvedTaskBinding:
    task_type, reward_backend = resolve_configured_task_backend_selection(
        reward_config=reward_config,
        env=env,
        default_reward_backend=default_reward_backend,
    )
    return resolve_task_binding(task_type=task_type, reward_backend=reward_backend)


def apply_resolved_task_binding(
    *,
    task_type: str,
    reward_backend: str,
    reward_config: Mapping[str, Any] | None = None,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, Any]:
    binding = resolve_task_binding(task_type=task_type, reward_backend=reward_backend)

    updated_reward_config = dict(reward_config or {})
    updated_reward_config["task_type"] = binding.task_type
    updated_reward_config["reward_backend"] = binding.reward_backend
    updated_reward_config["reward_backend_default"] = binding.reward_backend

    target_env = env if env is not None else os.environ
    target_env["TASK_TYPE"] = binding.task_type
    target_env["REWARD_BACKEND"] = binding.reward_backend
    return updated_reward_config


def apply_resolved_task_backend_selection(
    *,
    task_type: str,
    reward_backend: str,
    reward_config: Mapping[str, Any] | None = None,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, Any]:
    return apply_resolved_task_binding(
        task_type=task_type,
        reward_backend=reward_backend,
        reward_config=reward_config,
        env=env,
    )


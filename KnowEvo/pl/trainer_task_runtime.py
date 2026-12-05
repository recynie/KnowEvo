"""Pure trainer-facing task/runtime helpers.

These helpers keep trainer task-selection logic testable without importing the
full trainer module and its heavier runtime dependencies.
"""

from __future__ import annotations

from typing import Any, Mapping

from .config import Config
from .task import ResolvedTaskBinding, resolve_configured_task_binding


def resolve_configured_trainer_task_binding(
    *,
    reward_config: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
    default_reward_backend: str = "stability",
) -> ResolvedTaskBinding:
    return resolve_configured_task_binding(
        reward_config=reward_config if reward_config is not None else dict(Config.get("reward", {}) or {}),
        env=env,
        default_reward_backend=default_reward_backend,
    )


def build_trainer_screening_objective(binding: ResolvedTaskBinding) -> dict[str, Any]:
    return {
        "name": binding.task_type,
        "task_type": binding.task_type,
        "reward_backend": binding.reward_backend,
        "comparison_field": "score_delta",
        "improvement_if": "negative" if binding.task_type == "stability" else "positive",
    }


def task_declares_structure_artifact(binding: ResolvedTaskBinding) -> bool:
    return binding.task_definition.artifact_policy.declares_wild_type_structure

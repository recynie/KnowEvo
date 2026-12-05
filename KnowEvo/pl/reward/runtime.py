"""Reward runtime helpers for provider/task resolution and cache policy."""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from typing import Any, Mapping, MutableMapping

from KnowEvo.pl.task.contracts import TaskDefinition
from KnowEvo.pl.task.runtime import (
    apply_resolved_task_backend_selection as apply_resolved_task_backend_selection_v2,
    resolve_configured_task_backend_selection as resolve_configured_task_backend_selection_v2,
    resolve_configured_task_binding,
    resolve_task_backend_selection as resolve_task_backend_selection_v2,
    resolve_task_binding,
)

from .contracts import BackendCapability, TypedExtensionPayload
from .provider import RewardProvider
from .registry import create_provider
from .task_adapter import TaskAdapter
from .task_registry import create_task_adapter


class RewardBackendUnavailableError(RuntimeError):
    """Raised when a resolved reward backend fails availability preflight."""


def resolve_task_backend_selection(
    *,
    task_type: str | None,
    reward_backend: str | None,
) -> tuple[str, str]:
    return resolve_task_backend_selection_v2(
        task_type=task_type,
        reward_backend=reward_backend,
    )


def resolve_configured_task_backend_selection(
    *,
    reward_config: Mapping[str, Any] | None,
    env: Mapping[str, str] | None = None,
    default_reward_backend: str = "stability",
) -> tuple[str | None, str]:
    return resolve_configured_task_backend_selection_v2(
        reward_config=reward_config,
        env=env,
        default_reward_backend=default_reward_backend,
    )


def apply_resolved_task_backend_selection(
    *,
    task_type: str,
    reward_backend: str,
    reward_config: Mapping[str, Any] | None = None,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, Any]:
    return apply_resolved_task_backend_selection_v2(
        task_type=task_type,
        reward_backend=reward_backend,
        reward_config=reward_config,
        env=env,
    )


def validate_sequence_against_capability(sequence: str, capability: BackendCapability) -> None:
    normalized = (sequence or "").strip().upper()
    if not normalized:
        raise ValueError("sequence is empty")
    if len(normalized) > capability.max_sequence_length:
        raise ValueError(
            f"sequence exceeds max length {capability.max_sequence_length} for backend {capability.name}"
        )
    invalid = sorted({residue for residue in normalized if residue not in capability.accepted_alphabet})
    if invalid:
        invalid_text = ",".join(invalid)
        raise ValueError(
            f"sequence contains unsupported residues for backend {capability.name}: {invalid_text}"
        )


@dataclass
class ResolvedTaskRuntime:
    task_type: str
    reward_backend: str
    provider: RewardProvider
    task_adapter: TaskAdapter
    backend_capability: BackendCapability
    task_definition: TaskDefinition | None = None


@dataclass
class RewardRuntime:
    """Run-scoped runtime for provider resolution and cache management."""

    reward_backend: str
    provider: RewardProvider
    run_id: str
    task_type: str | None = None
    task_adapter: TaskAdapter | None = None
    backend_capability: BackendCapability | None = None
    task_definition: TaskDefinition | None = None

    def reset_run(self) -> None:
        self.run_id = secrets.token_hex(8)

    def cache_namespace(self) -> str:
        namespace_prefix = self.task_type or self.reward_backend
        return f"{namespace_prefix}:{self.run_id}"

    def build_sequence_cache_key(self, sequence: str) -> str:
        normalized = (sequence or "").strip().upper()
        payload = {
            "sequence": normalized,
        }
        serialized = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]

    async def evaluate_sequence(
        self,
        sequence: str,
        protein_data: dict[str, Any],
        *,
        extension: TypedExtensionPayload | None = None,
    ) -> dict[str, Any]:
        capability = self.backend_capability or await self.provider.get_capability()
        validate_sequence_against_capability(sequence, capability)
        self.provider.validate_input(sequence, protein_data)

        try:
            payload = await self.provider.score_sequence(
                sequence,
                protein_data,
                extension=extension,
            )
        except Exception as exc:
            return {
                "valid": False,
                "error": str(exc),
                "payload": {},
            }

        provider_valid = bool(payload.get("valid", True)) if isinstance(payload, dict) else False
        provider_error = payload.get("error") if isinstance(payload, dict) else "invalid payload type"

        return {
            "valid": provider_valid,
            "error": None if provider_valid else str(provider_error or "provider returned invalid payload"),
            "payload": payload if isinstance(payload, dict) else {},
        }


async def resolve_task_runtime(
    *,
    task_type: str | None,
    reward_backend: str | None,
    config: dict[str, Any] | None = None,
    verify_backend_availability: bool = False,
) -> ResolvedTaskRuntime:
    binding = resolve_task_binding(
        task_type=task_type,
        reward_backend=reward_backend,
    )
    provider = create_provider(binding.reward_backend, config=config)
    capability = await provider.get_capability()
    if capability.name != binding.reward_backend:
        raise ValueError(
            f"Provider capability name {capability.name} does not match resolved backend {binding.reward_backend}"
        )
    binding.task_definition.validate_backend_capability(capability)
    if verify_backend_availability:
        try:
            await provider.assert_backend_available()
        except Exception as exc:
            raise RewardBackendUnavailableError(
                f"Reward backend {binding.reward_backend} is unavailable: {exc}"
            ) from exc
    task_adapter = create_task_adapter(
        binding.task_type,
        task_definition=binding.task_definition,
    )
    task_adapter.validate_backend_capability(capability)
    return ResolvedTaskRuntime(
        task_type=binding.task_type,
        reward_backend=binding.reward_backend,
        provider=provider,
        task_adapter=task_adapter,
        backend_capability=capability,
        task_definition=binding.task_definition,
    )


async def resolve_configured_task_runtime(
    *,
    reward_config: Mapping[str, Any] | None,
    env: Mapping[str, str] | None = None,
    config: dict[str, Any] | None = None,
    default_reward_backend: str = "stability",
    verify_backend_availability: bool = False,
) -> ResolvedTaskRuntime:
    binding = resolve_configured_task_binding(
        reward_config=reward_config,
        env=env,
        default_reward_backend=default_reward_backend,
    )
    return await resolve_task_runtime(
        task_type=binding.task_type,
        reward_backend=binding.reward_backend,
        config=config,
        verify_backend_availability=verify_backend_availability,
    )


def build_runtime(
    reward_backend: str | None,
    *,
    task_type: str | None = None,
    config: dict[str, Any] | None = None,
) -> RewardRuntime:
    binding = resolve_task_binding(
        task_type=task_type,
        reward_backend=reward_backend,
    )
    provider = create_provider(binding.reward_backend, config=config)
    return RewardRuntime(
        task_type=binding.task_type,
        reward_backend=binding.reward_backend,
        provider=provider,
        task_adapter=create_task_adapter(
            binding.task_type,
            task_definition=binding.task_definition,
        ),
        run_id=secrets.token_hex(8),
        task_definition=binding.task_definition,
    )


def build_extension_payload(
    *,
    runtime: dict[str, Any] | None = None,
    provider: dict[str, Any] | None = None,
) -> TypedExtensionPayload:
    return TypedExtensionPayload(
        runtime=dict(runtime or {}),
        provider=dict(provider or {}),
    )

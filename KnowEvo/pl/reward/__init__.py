"""Backend-agnostic reward comparison and task evaluation exports."""

from .adapter import DeferredRewardRequest, RewardAdapter
from .contracts import (
    BackendCapability,
    RewardComparison,
    RewardInput,
    RewardResult,
    TaskEvaluation,
    TaskFeedbackItem,
    TypedExtensionPayload,
)
from .provider import RewardProvider
from .registry import create_provider
from .runtime import (
    RewardBackendUnavailableError,
    ResolvedTaskRuntime,
    RewardRuntime,
    apply_resolved_task_backend_selection,
    build_extension_payload,
    build_runtime,
    resolve_configured_task_backend_selection,
    resolve_configured_task_runtime,
    resolve_task_backend_selection,
    resolve_task_runtime,
    validate_sequence_against_capability,
)
from .task_adapter import TaskAdapter
from .task_registry import create_task_adapter, get_registered_task_definition
from ..task import (
    ResolvedTaskBinding,
    TaskArtifactPolicy,
    TaskDefinition,
    TaskSchemaField,
    TaskSelfCheckCase,
    create_task_definition,
    resolve_configured_task_binding,
    resolve_task_binding,
)

__all__ = [
    "BackendCapability",
    "DeferredRewardRequest",
    "RewardBackendUnavailableError",
    "ResolvedTaskRuntime",
    "RewardAdapter",
    "RewardComparison",
    "RewardInput",
    "RewardResult",
    "RewardProvider",
    "RewardRuntime",
    "TaskAdapter",
    "TaskArtifactPolicy",
    "TaskDefinition",
    "TaskEvaluation",
    "TaskFeedbackItem",
    "TaskSchemaField",
    "TaskSelfCheckCase",
    "TypedExtensionPayload",
    "ResolvedTaskBinding",
    "apply_resolved_task_backend_selection",
    "build_extension_payload",
    "build_runtime",
    "create_provider",
    "create_task_adapter",
    "create_task_definition",
    "get_registered_task_definition",
    "resolve_configured_task_binding",
    "resolve_configured_task_backend_selection",
    "resolve_configured_task_runtime",
    "resolve_task_binding",
    "resolve_task_backend_selection",
    "resolve_task_runtime",
    "validate_sequence_against_capability",
]

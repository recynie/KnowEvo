"""Task adapter interface for interpreting backend comparisons."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
from typing import TYPE_CHECKING

from .contracts import BackendCapability, RewardComparison, TaskEvaluation

if TYPE_CHECKING:
    from KnowEvo.pl.task.contracts import TaskDefinition


class TaskAdapter(ABC):
    """Maps backend-agnostic score comparisons into explicit task outcomes."""

    task_type: str
    backend_name: str
    task_definition: "TaskDefinition | None" = None

    def bind_task_definition(self, task_definition: "TaskDefinition") -> None:
        self.task_definition = task_definition

    def _require_task_definition(self) -> "TaskDefinition":
        if self.task_definition is None:
            raise RuntimeError(
                f"TaskAdapter {self.__class__.__name__} is missing task_definition binding. "
                "Bind task_definition via create_task_adapter(...) or bind_task_definition(...)."
            )
        return self.task_definition

    @abstractmethod
    def validate_backend_capability(self, capability: BackendCapability) -> None:
        """Validate that a backend capability can support this task."""

    @abstractmethod
    def evaluate(self, comparison: RewardComparison) -> TaskEvaluation:
        """Convert a backend comparison into task-specific evaluation output."""

    def allows_wild_type_structure(self, capability: BackendCapability) -> bool:
        """Return whether the task artifact policy allows wild-type structure input."""
        task_definition = self._require_task_definition()
        return task_definition.artifact_policy.allows_wild_type_structure(capability)

    def requires_wild_type_structure(self, capability: BackendCapability) -> bool:
        """Return whether the task artifact policy requires wild-type structure input."""
        task_definition = self._require_task_definition()
        return task_definition.artifact_policy.requires_wild_type_structure(capability)

    @abstractmethod
    def build_objective(self, *, reward_backend: str, capability: BackendCapability) -> dict[str, Any]:
        """Build a generator-friendly objective payload for this task/runtime."""

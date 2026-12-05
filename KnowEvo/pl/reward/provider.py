"""Abstract reward provider interface."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict

from .contracts import BackendCapability, TypedExtensionPayload

logger = logging.getLogger(__name__)


class RewardProvider(ABC):
    """Abstract interface for reward backend implementations."""

    @abstractmethod
    async def get_capability(self) -> BackendCapability:
        """Return backend capability metadata."""

    @abstractmethod
    async def score_sequence(
        self,
        sequence: str,
        protein_data: Dict[str, Any],
        extension: TypedExtensionPayload | None = None,
    ) -> Dict[str, Any]:
        """Score a single sequence and return the raw backend payload."""

    @abstractmethod
    def validate_input(
        self,
        sequence: str,
        protein_data: Dict[str, Any],
    ) -> None:
        """Validate the provider input before scoring."""

    def extract_score(self, raw_payload: Dict[str, Any]) -> float:
        """Extract the backend-specific score from a raw payload."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement extract_score() for adapter use."
        )

    def describe_backend_state(self) -> Dict[str, Any]:
        """Return backend provenance/configuration details for reproducible results."""
        return {}

    async def assert_backend_available(self) -> None:
        """Validate that the configured backend endpoint/runtime is reachable.

        Providers backed by remote services should override this to perform a fast
        health or connectivity check. Local providers can keep the default no-op.
        """
        return None

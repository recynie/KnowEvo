from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from KnowEvo.pl.task import get_task_definition, normalize_task_type


@dataclass(frozen=True)
class TaskPackDefinition:
    task_type: str
    default_block_sources: tuple[str, ...]
    default_generator_program_path: Path


def get_task_pack_definition(task_type: str) -> TaskPackDefinition:
    normalized = normalize_task_type(task_type)
    if normalized == "stability":
        from .stability import DEFAULT_BLOCK_SOURCES
        from .stability import default_generator_program as stability_program

        return TaskPackDefinition(
            task_type="stability",
            default_block_sources=tuple(DEFAULT_BLOCK_SOURCES),
            default_generator_program_path=Path(stability_program.__file__).resolve(),
        )
    if normalized == "solubility":
        from .solubility import DEFAULT_BLOCK_SOURCES
        from .solubility import default_generator_program as solubility_program

        return TaskPackDefinition(
            task_type="solubility",
            default_block_sources=tuple(DEFAULT_BLOCK_SOURCES),
            default_generator_program_path=Path(solubility_program.__file__).resolve(),
        )
    raise ValueError(f"No task pack is registered for task_type={task_type!r}")


def get_default_block_sources(task_type: str) -> tuple[str, ...]:
    return get_task_pack_definition(task_type).default_block_sources


def get_default_generator_program_path(task_type: str) -> Path:
    return get_task_pack_definition(task_type).default_generator_program_path


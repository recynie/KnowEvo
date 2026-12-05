from __future__ import annotations

from typing import Any, BinaryIO

try:
    import tomllib as _toml
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    import tomli as _toml


def load(fp: BinaryIO) -> dict[str, Any]:
    return _toml.load(fp)


def loads(s: str) -> dict[str, Any]:
    return _toml.loads(s)

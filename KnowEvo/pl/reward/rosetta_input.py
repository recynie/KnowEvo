"""Shared Rosetta input validation helpers."""

from __future__ import annotations

ROSETTA_SUPPORTED_RESIDUES = "ACDEFGHIKLMNPQRSTVWYX"
ROSETTA_MAX_SEQUENCE_LENGTH = 1000
_ROSETTA_ALLOWED_RESIDUES = frozenset(ROSETTA_SUPPORTED_RESIDUES)


def normalize_rosetta_sequence(
    sequence: str,
    *,
    label: str,
    max_sequence_length: int | None = None,
) -> str:
    normalized = (sequence or "").strip().upper()
    if not normalized:
        raise ValueError(f"{label} sequence is empty")
    if max_sequence_length is not None and len(normalized) > max_sequence_length:
        raise ValueError(
            f"{label} sequence exceeds max length {max_sequence_length} for Rosetta scoring"
        )
    invalid = sorted({ch for ch in normalized if ch not in _ROSETTA_ALLOWED_RESIDUES})
    if invalid:
        invalid_text = ",".join(invalid)
        raise ValueError(
            f"{label} sequence contains unsupported residue codes: {invalid_text}. "
            f"Rosetta scoring supports only {ROSETTA_SUPPORTED_RESIDUES}."
        )
    return normalized

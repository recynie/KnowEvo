from __future__ import annotations

"""Shared helpers for canonical revision workspace schema exports."""

from copy import deepcopy
from typing import Any, Iterable, Mapping


ROSETTA_PROVIDER_EXTENSION_KEYS = (
    "stability_scores",
    "energy_deltas",
    "raw_baseline_payload",
    "raw_candidate_payload",
    "energy_profile_totals",
)

ROSETTA_COMPACT_PROVIDER_EXTENSION_KEYS = (
    "stability_scores",
    "energy_deltas",
    "energy_profile_totals",
)


def _has_content(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (str, bytes)):
        return bool(value)
    if isinstance(value, (dict, list, tuple, set)):
        return bool(value)
    return True


def extract_task_artifacts_payload(visible_input: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(visible_input, Mapping):
        return {}
    task_artifacts = visible_input.get("task_artifacts")
    if not isinstance(task_artifacts, Mapping):
        return {}
    return deepcopy(dict(task_artifacts))


def provider_extension_value(payload: Mapping[str, Any] | None, key: str) -> Any:
    if not isinstance(payload, Mapping):
        return None
    provider_extensions = payload.get("provider_extensions")
    if isinstance(provider_extensions, Mapping) and key in provider_extensions:
        return deepcopy(provider_extensions.get(key))
    if key in payload:
        return deepcopy(payload.get(key))
    return None


def extract_provider_extensions(
    payload: Mapping[str, Any] | None,
    *,
    reward_backend: str,
) -> dict[str, Any]:
    if str(reward_backend or "").strip() != "rosetta":
        return {}

    extracted: dict[str, Any] = {}
    for key in ROSETTA_PROVIDER_EXTENSION_KEYS:
        value = provider_extension_value(payload, key)
        if _has_content(value):
            extracted[key] = value
    return extracted


def ranked_provider_terms(
    payload: Mapping[str, Any] | None,
    *,
    reward_backend: str,
    direction: str = "positive",
    limit: int = 3,
) -> list[dict[str, Any]]:
    if str(reward_backend or "").strip() != "rosetta":
        return []

    energy_deltas = provider_extension_value(payload, "energy_deltas")
    if not isinstance(energy_deltas, Mapping):
        return []

    if direction == "negative":
        candidates = [
            {"term": str(term), "delta": float(delta)}
            for term, delta in energy_deltas.items()
            if isinstance(delta, (int, float)) and float(delta) < 0.0
        ]
        ranked = sorted(candidates, key=lambda item: item["delta"])
    else:
        candidates = [
            {"term": str(term), "delta": float(delta)}
            for term, delta in energy_deltas.items()
            if isinstance(delta, (int, float)) and float(delta) > 0.0
        ]
        ranked = sorted(candidates, key=lambda item: item["delta"], reverse=True)
    return ranked[: max(0, int(limit))]


def positive_provider_terms(
    payload: Mapping[str, Any] | None,
    *,
    reward_backend: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    return ranked_provider_terms(
        payload,
        reward_backend=reward_backend,
        direction="positive",
        limit=limit,
    )


def extract_compact_provider_extensions(
    payload: Mapping[str, Any] | None,
    *,
    reward_backend: str,
    term_limit: int = 5,
) -> dict[str, Any]:
    if str(reward_backend or "").strip() != "rosetta":
        return {}

    extracted: dict[str, Any] = {}
    for key in ROSETTA_COMPACT_PROVIDER_EXTENSION_KEYS:
        value = provider_extension_value(payload, key)
        if _has_content(value):
            extracted[key] = value

    positive_terms = ranked_provider_terms(
        payload,
        reward_backend=reward_backend,
        direction="positive",
        limit=term_limit,
    )
    negative_terms = ranked_provider_terms(
        payload,
        reward_backend=reward_backend,
        direction="negative",
        limit=term_limit,
    )
    if positive_terms:
        extracted["energy_deltas_top_positive"] = positive_terms
    if negative_terms:
        extracted["energy_deltas_top_negative"] = negative_terms
    if _has_content(provider_extension_value(payload, "raw_baseline_payload")) or _has_content(
        provider_extension_value(payload, "raw_candidate_payload")
    ):
        extracted["raw_payload_available_in_detail"] = True
    return extracted


def build_provider_diagnostics(
    *,
    reward_backend: str,
    accepted_failures: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    if str(reward_backend or "").strip() != "rosetta":
        return {}

    adverse_term_counts: dict[str, dict[str, Any]] = {}
    for payload in accepted_failures:
        for term in positive_provider_terms(payload, reward_backend=reward_backend):
            entry = adverse_term_counts.setdefault(
                term["term"],
                {"term": term["term"], "count": 0, "max_delta": 0.0},
            )
            entry["count"] += 1
            entry["max_delta"] = max(float(entry["max_delta"]), float(term["delta"]))

    return {
        "rosetta": {
            "adverse_energy_terms": sorted(
                adverse_term_counts.values(),
                key=lambda item: (-int(item["count"]), -float(item["max_delta"]), str(item["term"])),
            )
        }
    }

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import asdict, is_dataclass
import hashlib
import re
import threading
from typing import Any
from .config import Config
from .code_exec import (
    GeneratorInput,
    ProgramRegistry,
    execute_generator_program,
    format_code_exec_result,
    resolve_allowed_mutation_types,
)
from .mutation_utils import apply_mutations
from .pocketflow import AsyncNode
import json
import logging
logger=logging.getLogger(__name__)
from KnowEvo.backends.rosetta import ESMFoldClient, resolve_server_url_selector
from KnowEvo.env import load_KnowEvo_dotenv
from KnowEvo.backends.saprot.http_client import SaProtClient
from KnowEvo.pl.reward import (
    DeferredRewardRequest,
    RewardAdapter,
    RewardResult,
    ResolvedTaskRuntime,
    create_provider,
    resolve_configured_task_runtime,
    resolve_task_runtime,
    validate_sequence_against_capability,
)
from KnowEvo.pl.reward.rosetta_input import (
    ROSETTA_MAX_SEQUENCE_LENGTH,
    normalize_rosetta_sequence,
)
from KnowEvo.pl.reward.task_registry import normalize_reward_backend_name as normalize_canonical_reward_backend_name
from KnowEvo.pl.reward.task_registry import normalize_task_type
from os import getenv
load_KnowEvo_dotenv()

def _parse_server_max_concurrency(raw_value: str | None = None) -> int:
    value = raw_value if raw_value is not None else getenv("SERVER_MAX_CONCURRENCY")
    if value is None or not str(value).strip():
        return 1
    try:
        parsed = int(str(value).strip())
    except ValueError as exc:
        raise ValueError("SERVER_MAX_CONCURRENCY must be a positive integer.") from exc
    if parsed <= 0:
        raise ValueError("SERVER_MAX_CONCURRENCY must be a positive integer.")
    return parsed


def _parse_server_initial_weights(raw_value: str | None = None) -> list[float] | None:
    value = raw_value if raw_value is not None else getenv("SERVER_INITIAL_WEIGHTS")
    if value is None or not str(value).strip():
        return None
    parts = [part.strip() for part in str(value).split(",") if part.strip()]
    if not parts:
        return None
    try:
        parsed = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError("SERVER_INITIAL_WEIGHTS must be a comma-separated list of positive floats.") from exc
    if any(item <= 0.0 for item in parsed):
        raise ValueError("SERVER_INITIAL_WEIGHTS must be a comma-separated list of positive floats.")
    return parsed


_SERVER_MAX_CONCURRENCY = _parse_server_max_concurrency()
_SERVER_INITIAL_WEIGHTS = _parse_server_initial_weights()


_ESMFOLD_DEVICES = list(Config.get("esmfold", {}).get("devices", []))
if not _ESMFOLD_DEVICES:
    _ESMFOLD_DEVICES = ["cpu"]

def _parse_server_urls() -> str | list[str]:
    return resolve_server_url_selector(
        server_url=getenv("SERVER_URL"),
        server_urls=getenv("SERVER_URLS"),
    )


_SCORING_SERVER_URL = _parse_server_urls()

if isinstance(_SCORING_SERVER_URL, list):
    manager = ESMFoldClient(
        server_url=_SCORING_SERVER_URL,
        device_ids=_ESMFOLD_DEVICES,
        initial_server_weights=_SERVER_INITIAL_WEIGHTS,
    )
    logger.debug(
        "Scoring client: multiple servers SERVER_URLS initial_weights=%s server_max_concurrency=%d",
        _SERVER_INITIAL_WEIGHTS,
        _SERVER_MAX_CONCURRENCY,
    )
elif _SCORING_SERVER_URL != "http://localhost:8000":
    manager = ESMFoldClient(
        server_url=_SCORING_SERVER_URL,
        device_ids=_ESMFOLD_DEVICES,
        initial_server_weights=_SERVER_INITIAL_WEIGHTS,
    )
    logger.debug(
        "Scoring client: single server SERVER_URL=%s initial_weights=%s server_max_concurrency=%d",
        _SCORING_SERVER_URL,
        _SERVER_INITIAL_WEIGHTS,
        _SERVER_MAX_CONCURRENCY,
    )
else:
    manager = ESMFoldClient(
        device_ids=_ESMFOLD_DEVICES,
        initial_server_weights=_SERVER_INITIAL_WEIGHTS,
    )
    logger.debug(
        "Scoring client: default server http://localhost:8000 initial_weights=%s server_max_concurrency=%d",
        _SERVER_INITIAL_WEIGHTS,
        _SERVER_MAX_CONCURRENCY,
    )

_SAPROT_SERVER_URL = getenv("SAPROT_SERVER_URL", "").strip() or (
    str(Config.get("saprot", {}).get("server_url") or "http://localhost:8011")
)
_saprot_client = SaProtClient(server_url=_SAPROT_SERVER_URL)
logger.debug("SaProt scoring client configured: %s", _SAPROT_SERVER_URL)

_ROSETTA_AVAILABLE = None
_REWARD_PROVIDER_CACHE: dict[tuple[str, str], object] = {}
_REWARD_PROVIDER_CACHE_LOCK = threading.Lock()
_RESOLVED_TASK_RUNTIME_CACHE: dict[str, tuple[ResolvedTaskRuntime, dict]] = {}
_RESOLVED_TASK_RUNTIME_PENDING: dict[str, Future] = {}
_RESOLVED_TASK_RUNTIME_CACHE_LOCK = threading.Lock()

def _check_rosetta_availability() -> bool:
    """Check if any Rosetta server is available."""
    global _ROSETTA_AVAILABLE
    if _ROSETTA_AVAILABLE is True:
        return _ROSETTA_AVAILABLE

    try:
        assert_any_server_reachable = getattr(manager, "assert_any_server_reachable", None)
        if callable(assert_any_server_reachable):
            assert_any_server_reachable(timeout=2.0)
        _ROSETTA_AVAILABLE = True
        return True
    except Exception as e:
        _ROSETTA_AVAILABLE = False
        logger.warning("Rosetta backend is unavailable: %s", e)
        return False


def _resolve_reward_backend_selection(reward_backend: str) -> dict:
    requested_backend = str(reward_backend or "").strip() or None
    resolved_backend = _normalize_reward_backend_name(requested_backend)

    return {
        "requested_backend": requested_backend,
        "resolved_backend": resolved_backend,
    }


def _build_reward_provider_config() -> dict:
    provider_config = {
        "server_url": getenv("SERVER_URL"),
        "server_urls": getenv("SERVER_URLS"),
        "server_max_concurrency": str(_SERVER_MAX_CONCURRENCY),
        "server_initial_weights": (
            ",".join(str(weight) for weight in _SERVER_INITIAL_WEIGHTS)
            if _SERVER_INITIAL_WEIGHTS
            else ""
        ),
        "devices": list(_ESMFOLD_DEVICES),
        "esmfold": dict(Config.get("esmfold", {}) or {}),
        "saprot_server_url": _SAPROT_SERVER_URL,
    }
    return provider_config


def _build_resolved_task_runtime_cache_key(
    *,
    task_type: str | None,
    reward_backend: str | None,
    provider_config: dict,
) -> str:
    reward_config = dict(Config.get("reward", {}) or {})
    payload = {
        "requested_task_type": task_type if task_type is not None else reward_config.get("task_type"),
        "requested_reward_backend": (
            reward_backend if reward_backend is not None else reward_config.get("reward_backend")
        ),
        "provider_config": provider_config,
        "reward_config": reward_config,
    }
    return json.dumps(payload, sort_keys=True, default=str)


async def _resolve_active_task_runtime(
    *,
    task_type: str | None,
    reward_backend: str | None,
    shared: dict | None = None,
) -> tuple[ResolvedTaskRuntime, dict]:
    cached_runtime = None
    cached_backend_state = None
    if isinstance(shared, dict):
        cached_runtime = shared.get("_resolved_task_runtime")
        cached_backend_state = shared.get("_resolved_task_runtime_backend_state")
    if isinstance(cached_runtime, ResolvedTaskRuntime):
        requested_task_type = normalize_task_type(task_type) if task_type is not None else None
        requested_backend = _normalize_reward_backend_name(reward_backend) if reward_backend is not None else None
        if (
            (requested_task_type is None or requested_task_type == cached_runtime.task_type)
            and (requested_backend is None or requested_backend == cached_runtime.reward_backend)
        ):
            if isinstance(cached_backend_state, dict):
                return cached_runtime, deepcopy(cached_backend_state)
            backend_state = _describe_reward_backend_state(
                reward_backend=cached_runtime.reward_backend,
                backend_state=cached_runtime.provider.describe_backend_state(),
            )
            if isinstance(shared, dict):
                shared["_resolved_task_runtime_backend_state"] = deepcopy(backend_state)
            return cached_runtime, backend_state

    provider_config = _build_reward_provider_config()
    runtime_cache_key = _build_resolved_task_runtime_cache_key(
        task_type=task_type,
        reward_backend=reward_backend,
        provider_config=provider_config,
    )
    pending_future: Future | None = None
    pending_owner = False
    with _RESOLVED_TASK_RUNTIME_CACHE_LOCK:
        cached_entry = _RESOLVED_TASK_RUNTIME_CACHE.get(runtime_cache_key)
        if cached_entry is not None:
            cached_runtime, cached_backend_state = cached_entry
            if isinstance(shared, dict):
                shared["_resolved_task_runtime"] = cached_runtime
                shared["_resolved_task_runtime_backend_state"] = deepcopy(cached_backend_state)
            return cached_runtime, deepcopy(cached_backend_state)
        pending_future = _RESOLVED_TASK_RUNTIME_PENDING.get(runtime_cache_key)
        if pending_future is None:
            pending_future = Future()
            _RESOLVED_TASK_RUNTIME_PENDING[runtime_cache_key] = pending_future
            pending_owner = True

    if not pending_owner:
        resolved_runtime, backend_state = await asyncio.wrap_future(pending_future)
        if isinstance(shared, dict):
            shared["_resolved_task_runtime"] = resolved_runtime
            shared["_resolved_task_runtime_backend_state"] = deepcopy(backend_state)
        return resolved_runtime, deepcopy(backend_state)

    if task_type is not None or reward_backend is not None:
        try:
            resolved = await resolve_task_runtime(
                task_type=task_type,
                reward_backend=reward_backend,
                config=provider_config,
            )
        except Exception as exc:
            with _RESOLVED_TASK_RUNTIME_CACHE_LOCK:
                pending = _RESOLVED_TASK_RUNTIME_PENDING.pop(runtime_cache_key, None)
                if pending is not None and not pending.done():
                    pending.set_exception(exc)
            raise
    else:
        try:
            resolved = await resolve_configured_task_runtime(
                reward_config=dict(Config.get("reward", {}) or {}),
                config=provider_config,
                default_reward_backend="stability",
            )
        except Exception as exc:
            with _RESOLVED_TASK_RUNTIME_CACHE_LOCK:
                pending = _RESOLVED_TASK_RUNTIME_PENDING.pop(runtime_cache_key, None)
                if pending is not None and not pending.done():
                    pending.set_exception(exc)
            raise
    backend_state = _describe_reward_backend_state(
        reward_backend=resolved.reward_backend,
        backend_state=resolved.provider.describe_backend_state(),
    )
    with _RESOLVED_TASK_RUNTIME_CACHE_LOCK:
        _RESOLVED_TASK_RUNTIME_CACHE[runtime_cache_key] = (
            resolved,
            deepcopy(backend_state),
        )
        pending = _RESOLVED_TASK_RUNTIME_PENDING.pop(runtime_cache_key, None)
        if pending is not None and not pending.done():
            pending.set_result((resolved, deepcopy(backend_state)))
    if isinstance(shared, dict):
        shared["_resolved_task_runtime"] = resolved
        shared["_resolved_task_runtime_backend_state"] = deepcopy(backend_state)
    return resolved, backend_state


def _serialize_task_evaluation(task_evaluation) -> dict | None:
    if task_evaluation is None:
        return None
    if is_dataclass(task_evaluation):
        return asdict(task_evaluation)
    if isinstance(task_evaluation, dict):
        return deepcopy(task_evaluation)
    return None


def _task_summary_from_payload(
    evaluation=None,
    task_evaluation=None,
    reward_result=None,
    evaluation_summary=None,
    reward_summary=None,
) -> str:
    payload = _serialize_task_evaluation(evaluation)
    if isinstance(payload, dict):
        summary = payload.get("summary")
        if isinstance(summary, str) and summary.strip():
            return summary
    payload = _serialize_task_evaluation(task_evaluation)
    if isinstance(payload, dict):
        summary = payload.get("summary")
        if isinstance(summary, str) and summary.strip():
            return summary
    payload = _serialize_reward_result(reward_result)
    if isinstance(payload, dict):
        summary = payload.get("natural_language_summary")
        if isinstance(summary, str) and summary.strip():
            return summary
    if isinstance(evaluation_summary, str) and evaluation_summary.strip():
        return evaluation_summary
    if isinstance(reward_summary, str) and reward_summary.strip():
        return reward_summary
    return ""


def _lookup_task_bool(
    task_payload: dict | None,
    keys: tuple[str, ...],
) -> bool | None:
    if not isinstance(task_payload, dict):
        return None
    lookup = [task_payload]
    comparison = task_payload.get("comparison")
    if isinstance(comparison, dict):
        lookup.append(comparison)
    for container in lookup:
        for key in keys:
            value = container.get(key)
            if isinstance(value, bool):
                return value
    return None


def _lookup_task_number(
    task_payload: dict | None,
    keys: tuple[str, ...],
) -> float | None:
    if not isinstance(task_payload, dict):
        return None
    lookup = [task_payload]
    comparison = task_payload.get("comparison")
    if isinstance(comparison, dict):
        lookup.append(comparison)
    for container in lookup:
        for key in keys:
            value = container.get(key)
            if isinstance(value, (int, float)):
                return float(value)
    return None


def _normalize_task_feedback_items_payload(
    task_feedback_items,
    *,
    task_evaluation: dict | None = None,
) -> list[dict]:
    raw_items = task_feedback_items
    if raw_items is None and isinstance(task_evaluation, dict):
        raw_items = task_evaluation.get("feedback_items")
    if raw_items is None:
        return []
    if not isinstance(raw_items, list):
        raw_items = [raw_items]
    items: list[dict] = []
    for item in raw_items:
        if is_dataclass(item):
            items.append(asdict(item))
        elif isinstance(item, dict):
            items.append(deepcopy(item))
        else:
            items.append({"value": item})
    return items


def _evaluation_state_from_payload(
    *,
    success: bool | None,
    valid: bool | None,
) -> str:
    if valid is False:
        return "invalid"
    if success is True:
        return "success"
    if success is False:
        return "not_improved"
    return "unknown"


def _build_canonical_evaluation_payload(
    *,
    evaluation=None,
    task_evaluation=None,
    task_feedback_items=None,
    reward_result=None,
    task_type: str | None = None,
    reward_backend: str | None = None,
) -> dict:
    existing = _serialize_task_evaluation(evaluation)
    if isinstance(existing, dict) and existing:
        return existing
    task_payload = _serialize_task_evaluation(task_evaluation) or {}
    reward_payload = _serialize_reward_result(reward_result) or {}
    success = _lookup_task_bool(task_payload, ("success", "is_improved", "improved"))
    valid = _lookup_task_bool(task_payload, ("valid", "is_valid"))
    score_delta = _lookup_task_number(task_payload, ("score_delta", "delta", "raw_delta", "ddg"))
    if score_delta is None:
        score_delta = _lookup_task_number(reward_payload, ("score_delta", "delta", "raw_delta", "ddg"))
    normalized_score_gain = _lookup_task_number(
        task_payload,
        ("normalized_score_gain", "normalized_delta", "relative_improvement"),
    )
    if normalized_score_gain is None:
        normalized_score_gain = _lookup_task_number(
            reward_payload,
            ("normalized_score_gain",),
        )
    resolved_task_feedback_items = _normalize_task_feedback_items_payload(
        task_feedback_items,
        task_evaluation=task_payload,
    )
    resolved_task_type = str(
        task_payload.get("task_type")
        or task_type
        or reward_backend
        or reward_payload.get("backend_name")
        or ""
    ).strip()
    return {
        "task_type": resolved_task_type,
        "reward_backend": str(reward_backend or reward_payload.get("backend_name") or "").strip(),
        "success": success,
        "valid": valid,
        "state": _evaluation_state_from_payload(success=success, valid=valid),
        "summary": _task_summary_from_payload(
            task_evaluation=task_payload,
            reward_result=reward_payload,
        ),
        "score_delta": score_delta,
        "normalized_score_gain": normalized_score_gain,
        "task_feedback_items": resolved_task_feedback_items,
    }


def _evaluation_signal_from_payload(
    *,
    evaluation: dict | None,
    objective: dict | None = None,
) -> float | None:
    if not isinstance(evaluation, dict):
        return None
    normalized_score_gain = evaluation.get("normalized_score_gain")
    if isinstance(normalized_score_gain, (int, float)):
        return float(normalized_score_gain)
    score_delta = evaluation.get("score_delta")
    if not isinstance(score_delta, (int, float)):
        return None
    score_direction = str((objective or {}).get("score_direction") or "").strip().lower()
    if score_direction in {"minimize", "decrease", "lower", "negative"}:
        return -float(score_delta)
    if score_direction in {"maximize", "increase", "higher", "positive"}:
        return float(score_delta)
    improvement_if = str((objective or {}).get("improvement_if") or "").strip().lower()
    if improvement_if in {"negative", "decrease", "minimize", "lower"}:
        return -float(score_delta)
    return float(score_delta)


def _build_backend_extensions_payload(
    *,
    backend_extensions=None,
    reward_result=None,
    reward_backend_state: dict | None = None,
    reward_backend_resolution: dict | None = None,
    objective: dict | None = None,
    reward_backend: str | None = None,
) -> dict:
    if isinstance(backend_extensions, dict) and backend_extensions:
        return deepcopy(backend_extensions)
    reward_payload = _serialize_reward_result(reward_result) or {}
    return {
        "reward_backend": str(reward_backend or reward_payload.get("backend_name") or "").strip(),
        "reward_backend_state": deepcopy(reward_backend_state or {}),
        "reward_backend_resolution": deepcopy(reward_backend_resolution or {}),
        "objective": deepcopy(objective or {}),
        "reward_result": reward_payload,
        "raw_baseline_payload": deepcopy(reward_payload.get("raw_baseline_payload") or {}),
        "raw_candidate_payload": deepcopy(reward_payload.get("raw_candidate_payload") or {}),
    }


def _build_task_artifacts_payload(
    *,
    task_artifacts=None,
    energy_profile: dict | None = None,
    wild_type_bundle: dict | None = None,
) -> dict:
    payload = {}
    if isinstance(task_artifacts, dict):
        payload.update(deepcopy(task_artifacts))
    if isinstance(energy_profile, dict) and energy_profile:
        payload.setdefault("energy_profile", deepcopy(energy_profile))
    if isinstance(wild_type_bundle, dict):
        sanitized_structure = wild_type_bundle.get("sanitized_structure")
        if isinstance(sanitized_structure, dict) and sanitized_structure:
            payload.setdefault("wild_type_structure", deepcopy(sanitized_structure))
    return payload


def _clear_rosetta_compatibility_shims(shared: dict) -> None:
    shared.pop("stability_results", None)
    shared.pop("energy_profile", None)


def _should_export_rosetta_compatibility(
    *,
    task_type: str | None = None,
    reward_backend: str | None = None,
    reward_result=None,
) -> bool:
    backend_name = str(getattr(reward_result, "backend_name", "") or reward_backend or "").strip()
    try:
        normalized_backend = _normalize_reward_backend_name(backend_name) if backend_name else ""
    except Exception:
        normalized_backend = backend_name.lower()
    return normalized_backend == "rosetta" or str(task_type or "").strip().lower() == "stability"


def _set_rosetta_compatibility_shims(
    shared: dict,
    *,
    reward_result,
    evaluation: dict,
    objective: dict | None = None,
    task_type: str | None = None,
    reward_backend: str | None = None,
    valid: bool,
) -> dict | None:
    backend_name = str(getattr(reward_result, "backend_name", "") or reward_backend or "").strip()
    if not _should_export_rosetta_compatibility(
        task_type=task_type,
        reward_backend=reward_backend,
        reward_result=reward_result,
    ):
        _clear_rosetta_compatibility_shims(shared)
        return None
    if not valid:
        shared["stability_results"] = {}
        shared["energy_profile"] = {
            "ori_profile_totals": None,
            "ori_profile_per_residue": None,
            "mod_profile_totals": None,
            "mod_profile_per_residue": None,
        }
        return shared["energy_profile"]
    ori_profile = deepcopy(getattr(reward_result, "raw_baseline_payload", {}) or {})
    mod_profile = deepcopy(getattr(reward_result, "raw_candidate_payload", {}) or {})
    shared["stability_results"] = {
        "ori_stability_score": getattr(reward_result, "baseline_score", None),
        "mod_stability_score": getattr(reward_result, "candidate_score", None),
        "ddg": evaluation.get("score_delta"),
        "score_delta": evaluation.get("score_delta"),
        "score_label": (objective or {}).get("score_label") or backend_name,
        "score_direction": (objective or {}).get("score_direction"),
        "task_type": task_type,
        "reward_backend": reward_backend or backend_name,
        "reward_backend_version": getattr(reward_result, "backend_version", None),
        "reward_config_hash": getattr(reward_result, "config_hash", None),
        "is_improved": evaluation.get("success"),
        "task_evaluation_success": evaluation.get("success"),
        "task_evaluation_valid": evaluation.get("valid"),
    }
    shared["energy_profile"] = {
        "ori_profile_totals": ori_profile.get("totals"),
        "ori_profile_per_residue": ori_profile.get("per_residue"),
        "mod_profile_totals": mod_profile.get("totals"),
        "mod_profile_per_residue": mod_profile.get("per_residue"),
    }
    return shared["energy_profile"]


def _resolve_reward_provider(reward_backend: str):
    resolution = _resolve_reward_backend_selection(reward_backend)
    provider_config = _build_reward_provider_config()
    cache_key = (
        resolution["resolved_backend"],
        json.dumps(provider_config, sort_keys=True, default=str),
    )
    with _REWARD_PROVIDER_CACHE_LOCK:
        provider = _REWARD_PROVIDER_CACHE.get(cache_key)
        if provider is None:
            provider = create_provider(
                resolution["resolved_backend"],
                config=provider_config,
            )
            _REWARD_PROVIDER_CACHE[cache_key] = provider
    try:
        setattr(provider, "_KnowEvo_reward_backend_resolution", dict(resolution))
    except Exception:
        pass
    return provider


_PROGRAM_REGISTRY = ProgramRegistry()

def _make_failed_future(exc: Exception) -> Future:
    future: Future = Future()
    future.set_exception(exc)
    return future


def _make_resolved_future(value) -> Future:
    future: Future = Future()
    future.set_result(value)
    return future


def _submit_structure_request(sequence: str) -> Future:
    """Submit structure request only if Rosetta is available."""
    if not _check_rosetta_availability():
        return _make_failed_future(
            RuntimeError(
                "Rosetta backend is unavailable. Check SERVER_URL/SERVER_URLS "
                "or start a reachable scoring server."
            )
        )

    submit_structure = getattr(manager, "submit_structure", None)
    if callable(submit_structure):
        return submit_structure(sequence)
    return manager.submit_prompt(sequence, return_structure=True)


def _submit_saprot_request(sequence: str) -> Future:
    from concurrent.futures import ThreadPoolExecutor
    _executor = getattr(_submit_saprot_request, "_executor", None)
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="saprot_submit")
        _submit_saprot_request._executor = _executor
    return _executor.submit(_saprot_client.predict, sequence)


def _submit_scoring_request(sequence: str, reward_backend: str = "stability", protein_data: dict | None = None) -> Future:
    """Submit scoring request based on backend type.

    Only stability backend needs structure prediction from Rosetta.
    Sequence-only backends score sequences directly.
    """
    backend = _normalize_reward_backend_name(reward_backend)
    logger.debug("_submit_scoring_request: backend=%s seq_len=%d", backend, len(sequence))

    if backend == "saprot":
        return _submit_saprot_request(sequence)
    elif backend == "rosetta":
        return _submit_structure_request(sequence)
    else:
        # Non-structure backends are resolved lazily when RewardAdapter consumes them.
        return DeferredRewardRequest(
            sequence=sequence,
            protein_data=deepcopy(protein_data or {}),
        )


def _build_runtime_wild_type_structure(original_profile: dict) -> dict | None:
    """Build runtime structure info, returning None if structure is unavailable."""
    if not isinstance(original_profile, dict):
        return None

    structure = original_profile.get("structure")
    if not isinstance(structure, dict):
        return None

    pdb_path = str(structure.get("pdb_path") or "").strip()
    source = str(structure.get("source") or "esmfold").strip() or "esmfold"
    sequence_hash = str(structure.get("sequence_hash") or "").strip()

    if not pdb_path or not sequence_hash:
        return None

    if "stability_score" not in original_profile:
        return None

    return {
        "pdb_path": pdb_path,
        "stability_score": original_profile["stability_score"],
        "source": source,
        "sequence_hash": sequence_hash,
    }


def _sanitize_wild_type_structure(structure: dict | None) -> dict | None:
    if not isinstance(structure, dict):
        return None

    sanitized = {
        "structure_available": bool(structure.get("structure_available", True)),
        "source": str(structure.get("source") or "esmfold").strip() or "esmfold",
        "sequence_hash": str(structure.get("sequence_hash") or "").strip(),
    }
    if structure.get("stability_score") is not None:
        sanitized["stability_score"] = structure.get("stability_score")
    note_path = str(structure.get("note_path") or "").strip()
    if note_path:
        sanitized["note_path"] = note_path
    reason = str(structure.get("reason") or "").strip()
    if reason:
        sanitized["reason"] = reason
    return sanitized


def _sanitize_original_profile(original_profile: dict, sanitized_structure: dict | None) -> dict:
    sanitized_profile = dict(original_profile or {})
    sanitized_profile["structure"] = deepcopy(sanitized_structure)
    return sanitized_profile


def _build_wild_type_bundle_from_original_profile(
    original_profile: dict,
    *,
    release_after_use: bool,
    original_sequence: str | None = None,
    reward_backend: str = "stability",
    backend_state: dict | None = None,
) -> dict | None:
    """Build wild type bundle, returning None if structure is unavailable."""
    runtime_structure = _build_runtime_wild_type_structure(original_profile)
    if runtime_structure is None:
        logger.info("Structure unavailable - returning None bundle")
        return None

    sanitized_structure = _sanitize_wild_type_structure(runtime_structure)
    sanitized_original_profile = _sanitize_original_profile(original_profile, sanitized_structure)
    cache_sequence = original_sequence or runtime_structure.get("sequence_hash") or ""
    reward_cache_key = _build_reward_cache_key(
        cache_sequence,
        reward_backend=reward_backend,
        backend_state=backend_state,
    )
    return {
        "original_profile": deepcopy(original_profile),
        "sanitized_original_profile": sanitized_original_profile,
        "runtime_structure": runtime_structure,
        "sanitized_structure": sanitized_structure,
        "structure_path": str(runtime_structure.get("pdb_path") or "").strip(),
        "release_after_use": bool(release_after_use),
        "reward_cache_key": reward_cache_key,
        "wild_type_cache_key": reward_cache_key,
        "reward_backend": reward_backend,
        "reward_backend_state": deepcopy(backend_state) if isinstance(backend_state, dict) else None,
    }


def _build_sequence_reward_bundle_from_original_payload(
    original_payload: dict,
    *,
    original_sequence: str,
    reward_backend: str,
    backend_state: dict | None = None,
    release_after_use: bool = False,
    reason: str = "no_structure_information_available",
) -> dict | None:
    """Build a reusable sequence-only baseline reward bundle.

    Structure-free tasks still compare candidates against the same wild-type
    score. Carrying that raw baseline payload through the existing wild-type
    bundle channel avoids resubmitting the original sequence for every accepted
    block in the same sample.
    """
    if not isinstance(original_payload, dict):
        return None
    reward_backend = _normalize_reward_backend_name(reward_backend)
    reward_cache_key = _build_reward_cache_key(
        original_sequence,
        reward_backend=reward_backend,
        backend_state=backend_state,
    )
    no_structure = {
        "structure_available": False,
        "source": f"{reward_backend}_sequence_reward_baseline",
        "reason": reason,
    }
    return {
        "original_profile": deepcopy(original_payload),
        "sanitized_original_profile": deepcopy(original_payload),
        "runtime_structure": deepcopy(no_structure),
        "sanitized_structure": deepcopy(no_structure),
        "structure_path": "",
        "release_after_use": bool(release_after_use),
        "reward_cache_key": reward_cache_key,
        "wild_type_cache_key": reward_cache_key,
        "reward_backend": reward_backend,
        "reward_backend_state": deepcopy(backend_state) if isinstance(backend_state, dict) else None,
    }


def _release_wild_type_bundle(bundle: dict | None) -> None:
    if not isinstance(bundle, dict):
        return
    if not bool(bundle.get("release_after_use")):
        return
    structure_path = str(bundle.get("structure_path") or "").strip()
    release_structure = getattr(manager, "release_structure", None)
    if not structure_path or not callable(release_structure):
        return
    try:
        release_structure(structure_path)
    except Exception:
        logger.exception("Failed to release temporary wild-type structure: %s", structure_path)


def _normalize_reward_backend_name(value) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        return _get_configured_reward_backend_default()
    return normalize_canonical_reward_backend_name(normalized)


def _format_reward_backend_log(
    *,
    backend_name: str,
    baseline_score: float,
    candidate_score: float,
    delta: float,
) -> str:
    return (
        f"[backend:{_normalize_reward_backend_name(backend_name)}] "
        f"{baseline_score:.4f} → {candidate_score:.4f} ({delta:+.4f})"
    )


def _get_configured_reward_backend_default() -> str:
    env_backend = str(getenv("REWARD_BACKEND") or "").strip()
    if env_backend:
        return normalize_canonical_reward_backend_name(env_backend)
    reward_cfg = dict(Config.get("reward", {}) or {})
    configured_backend = reward_cfg.get("reward_backend")
    if configured_backend is None:
        configured_backend = reward_cfg.get("reward_backend_default", "stability")
    return normalize_canonical_reward_backend_name(str(configured_backend or "stability"))


_SAPROT_SUPPORTED_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
_SAPROT_MAX_SEQUENCE_LENGTH = 1024


def _normalize_scoring_sequence(
    seq: str,
    *,
    label: str,
    reward_backend: str = "stability",
    backend_capability=None,
) -> str:
    backend = _normalize_reward_backend_name(reward_backend)
    if backend_capability is not None:
        normalized = (seq or "").strip().upper()
        if backend == "rosetta":
            return normalize_rosetta_sequence(
                normalized,
                label=label,
                max_sequence_length=backend_capability.max_sequence_length,
            )
        validate_sequence_against_capability(normalized, backend_capability)
        return normalized
    if backend == "saprot":
        normalized = (seq or "").strip().upper()
        if not normalized:
            raise ValueError(f"{label} sequence is empty")
        if len(normalized) > _SAPROT_MAX_SEQUENCE_LENGTH:
            raise ValueError(
                f"{label} sequence exceeds max length {_SAPROT_MAX_SEQUENCE_LENGTH} for SaProt scoring"
            )
        invalid = sorted({ch for ch in normalized if ch not in _SAPROT_SUPPORTED_RESIDUES})
        if invalid:
            raise ValueError(
                f"{label} sequence contains unsupported residues: {','.join(invalid)}"
            )
        return normalized
    return normalize_rosetta_sequence(
        seq,
        label=label,
        max_sequence_length=ROSETTA_MAX_SEQUENCE_LENGTH,
    )


def _describe_reward_backend_state(
    *,
    reward_backend: str = "stability",
    backend_state: dict | None = None,
) -> dict:
    normalized_backend = _normalize_reward_backend_name(reward_backend)
    if isinstance(backend_state, dict):
        state = deepcopy(backend_state)
    else:
        state = {}
        try:
            provider = _resolve_reward_provider(normalized_backend)
            describe_state = getattr(provider, "describe_backend_state", None)
            if callable(describe_state):
                state = describe_state()
        except Exception:
            state = {}

    state["backend_name"] = str(state.get("backend_name") or normalized_backend)
    state["backend_version"] = str(state.get("backend_version") or "unknown")
    config_hash = str(state.get("config_hash") or "").strip()
    if not config_hash:
        serialized = json.dumps(state, sort_keys=True, default=str)
        config_hash = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    state["config_hash"] = config_hash
    return state


def _build_reward_cache_key(
    original_sequence: str,
    *,
    reward_backend: str = "stability",
    backend_state: dict | None = None,
) -> str:
    normalized_sequence = (original_sequence or "").strip().upper()
    backend_state = _describe_reward_backend_state(
        reward_backend=reward_backend,
        backend_state=backend_state,
    )
    payload = {
        "reward_backend": _normalize_reward_backend_name(reward_backend),
        "backend_name": backend_state.get("backend_name"),
        "backend_version": backend_state.get("backend_version"),
        "config_hash": backend_state.get("config_hash"),
        "sequence": normalized_sequence,
    }
    serialized = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def _extract_reward_cache_key(bundle: dict | None) -> str | None:
    if not isinstance(bundle, dict):
        return None
    for key in ("reward_cache_key", "wild_type_cache_key"):
        value = bundle.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _with_reward_cache_key(
    bundle: dict | None,
    *,
    reward_cache_key: str,
    reward_backend: str,
    backend_state: dict | None = None,
) -> dict | None:
    if not isinstance(bundle, dict):
        return None
    updated_bundle = deepcopy(bundle)
    updated_bundle["reward_cache_key"] = reward_cache_key
    updated_bundle["wild_type_cache_key"] = reward_cache_key
    updated_bundle["reward_backend"] = reward_backend
    if isinstance(backend_state, dict):
        updated_bundle["reward_backend_state"] = deepcopy(backend_state)
    return updated_bundle


def _serialize_reward_result(reward_result) -> dict | None:
    if reward_result is None:
        return None
    if is_dataclass(reward_result):
        return asdict(reward_result)
    if isinstance(reward_result, dict):
        return deepcopy(reward_result)
    return None


def _build_invalid_reward_result(
    error: str,
    *,
    reward_backend: str = "stability",
    backend_state: dict | None = None,
) -> RewardResult:
    backend_state = _describe_reward_backend_state(
        reward_backend=reward_backend,
        backend_state=backend_state,
    )
    backend_name = str(backend_state.get("backend_name") or reward_backend or "stability")
    return RewardResult(
        baseline_score=float("nan"),
        candidate_score=float("nan"),
        delta=float("nan"),
        is_improved=False,
        backend_name=backend_name,
        backend_version=str(backend_state.get("backend_version") or "unknown"),
        config_hash=str(backend_state.get("config_hash") or ""),
        natural_language_summary=(
            f"{backend_name.capitalize()} reward evaluation failed: {error}."
        ),
        raw_baseline_payload={},
        raw_candidate_payload={},
        valid=False,
        error=error,
    )


def _extract_int_positions(values) -> list[int]:
    positions: list[int] = []
    if values is None:
        return positions
    if not isinstance(values, (list, tuple, set)):
        values = [values]
    for value in values:
        if value is None:
            continue
        for match in re.findall(r"\d+", str(value)):
            pos = int(match)
            if pos > 0 and pos not in positions:
                positions.append(pos)
    return sorted(positions)


def _build_generator_constraints(seq: str, protein_data: dict, shared: dict) -> dict:
    protected_positions = {1}
    protected_positions.update(_extract_int_positions(protein_data.get("active_site_residues", [])))
    protected_positions.update(_extract_int_positions(shared.get("protected_positions", [])))
    allowed_types = resolve_allowed_mutation_types(
        shared.get("task_type"),
        shared.get("allowed_mutation_types"),
    )
    max_mutations = int(shared.get("max_mutations", 2) or 2)
    return {
        "sequence_length": len(seq),
        "protected_positions": sorted(protected_positions),
        "max_mutations": max(1, max_mutations),
        "allowed_mutation_types": allowed_types,
    }


def _build_generator_history(history_mut_info: list | None) -> list[dict]:
    history: list[dict] = []
    for idx, item in enumerate(history_mut_info or []):
        selected_block_nodes = item.get("selected_block_nodes") or []
        activated_blocks = item.get("activated_blocks") or []
        block_execution_trace = item.get("block_execution_trace") or []
        referred_blocks = item.get("referred_blocks") or []
        reward_result = _serialize_reward_result(item.get("reward_result"))
        task_evaluation = _serialize_task_evaluation(item.get("task_evaluation"))
        task_feedback_items = _normalize_task_feedback_items_payload(
            item.get("task_feedback_items"),
            task_evaluation=task_evaluation,
        )
        evaluation = _build_canonical_evaluation_payload(
            evaluation=item.get("evaluation"),
            task_evaluation=task_evaluation,
            task_feedback_items=task_feedback_items,
            reward_result=reward_result,
            task_type=item.get("task_type"),
            reward_backend=item.get("reward_backend"),
        )
        evaluation_summary = _task_summary_from_payload(
            evaluation=evaluation,
            task_evaluation=task_evaluation,
            reward_result=reward_result,
            evaluation_summary=item.get("evaluation_summary"),
            reward_summary=item.get("reward_summary"),
        )
        reward_summary = evaluation_summary
        task_artifacts = _build_task_artifacts_payload(
            task_artifacts=item.get("task_artifacts"),
            energy_profile=item.get("energy_profile"),
        )
        backend_extensions = _build_backend_extensions_payload(
            backend_extensions=item.get("backend_extensions"),
            reward_result=reward_result,
            reward_backend_state=item.get("reward_backend_state"),
            reward_backend_resolution=item.get("reward_backend_resolution"),
            objective=item.get("objective"),
            reward_backend=item.get("reward_backend"),
        )
        history.append(
            {
                "hop_index": int(item.get("hop_index", idx) or idx),
                "program_id": item.get("program_id"),
                "proposed_mutations": item.get("proposed_mutations", item.get("mutations")) or [],
                "applied_mutations": item.get("applied_mutations", item.get("mutations")) or [],
                "evaluation": evaluation,
                "evaluation_signal": item.get("evaluation_signal")
                if isinstance(item.get("evaluation_signal"), (int, float))
                else _evaluation_signal_from_payload(
                    evaluation=evaluation,
                    objective=backend_extensions.get("objective"),
                ),
                "evaluation_summary": evaluation_summary,
                "task_feedback_items": task_feedback_items,
                "backend_extensions": backend_extensions,
                "task_artifacts": task_artifacts,
                "stability_results": item.get("stability_results") or {},
                "energy_profile": item.get("energy_profile") or {},
                "reward_result": reward_result,
                "task_evaluation": task_evaluation,
                "reward_summary": reward_summary,
                "error": item.get("error"),
                "notes": item.get("notes", ""),
                "selected_block_nodes": selected_block_nodes,
                "activated_blocks": activated_blocks,
                "block_execution_trace": block_execution_trace,
                "referred_blocks": referred_blocks,
            }
        )
    return history


def _build_generator_objective(resolved_runtime: ResolvedTaskRuntime) -> dict:
    return resolved_runtime.task_adapter.build_objective(
        reward_backend=resolved_runtime.reward_backend,
        capability=resolved_runtime.backend_capability,
    )


def _serialize_generator_input(generator_input: GeneratorInput) -> str:
    return json.dumps(generator_input.to_dict(), ensure_ascii=False, indent=2, default=str)


class PrepareGeneratorInput(AsyncNode):
    """Prepare structured input for a code-based generator."""

    async def prep_async(self, shared):
        seq = shared['seq']
        protein_data: dict = shared['protein_data']
        prefetched_wild_type_bundle = shared.get("prefetched_wild_type_bundle")
        resolved_runtime, reward_backend_state = await _resolve_active_task_runtime(
            task_type=shared.get("task_type"),
            reward_backend=shared.get("reward_backend"),
            shared=shared,
        )
        if not isinstance(seq, str):
            logger.error(f"seq is not `str`, but: {seq}")
            seq = ''
        reward_cache_key = _build_reward_cache_key(
            seq,
            reward_backend=resolved_runtime.reward_backend,
            backend_state=reward_backend_state,
        )
        generator_input = GeneratorInput(
            sample_id=str(protein_data.get("id", protein_data.get("ec_number", "unknown"))),
            sequence=seq,
            protein_data=protein_data,
            hop_index=int(shared.get('current_context_idx', 0) or 0),
            history=_build_generator_history(shared.get('history_mut_info')),
            constraints=_build_generator_constraints(seq, protein_data, shared),
            objective=_build_generator_objective(resolved_runtime),
        )
        return {
            'base_prompt': _serialize_generator_input(generator_input),
            'seq': seq,
            'generator_input': generator_input,
            'prefetched_wild_type_bundle': prefetched_wild_type_bundle,
            'task_type': resolved_runtime.task_type,
            'reward_backend': resolved_runtime.reward_backend,
            'backend_capability': resolved_runtime.backend_capability,
            'structure_input_allowed': resolved_runtime.task_adapter.allows_wild_type_structure(
                resolved_runtime.backend_capability
            ),
            'structure_input_required': resolved_runtime.task_adapter.requires_wild_type_structure(
                resolved_runtime.backend_capability
            ),
            'reward_backend_state': reward_backend_state,
            'reward_cache_key': reward_cache_key,
            'protein_data': protein_data,
        }

    async def exec_async(self, prep_res):
        seq = prep_res['seq']
        prefetched_wild_type_bundle = prep_res.get("prefetched_wild_type_bundle")
        reward_backend = _normalize_reward_backend_name(prep_res.get("reward_backend", "stability"))
        reward_backend_state = prep_res.get("reward_backend_state")
        reward_cache_key = prep_res["reward_cache_key"]
        if not seq:
            logger.error("No sequence provided")
            raise RuntimeError("No sequence provided")

        try:
            scoring_seq = _normalize_scoring_sequence(
                seq,
                label="Original",
                reward_backend=reward_backend,
                backend_capability=prep_res.get("backend_capability"),
            )
        except ValueError as exc:
            logger.warning("Skipping scoring submit for original sequence: %s", exc)
            return {
                'fut_original': _make_failed_future(exc),
                'scoring_ready': False,
                'scoring_error': str(exc),
                'prefetched_wild_type_bundle': None,
            }

        if not prep_res.get("structure_input_allowed", False):
            stored_key = _extract_reward_cache_key(prefetched_wild_type_bundle)
            if stored_key == reward_cache_key and isinstance(prefetched_wild_type_bundle, dict):
                original_profile = deepcopy(
                    prefetched_wild_type_bundle.get("original_profile")
                    or prefetched_wild_type_bundle.get("sanitized_original_profile")
                )
                if isinstance(original_profile, dict):
                    return {
                        'fut_original': _make_resolved_future(original_profile),
                        'scoring_ready': True,
                        'scoring_error': None,
                        'prefetched_wild_type_bundle': _with_reward_cache_key(
                            prefetched_wild_type_bundle,
                            reward_cache_key=reward_cache_key,
                            reward_backend=reward_backend,
                            backend_state=reward_backend_state,
                        ),
                    }
            return {
                'fut_original': _submit_scoring_request(
                    scoring_seq,
                    reward_backend=reward_backend,
                    protein_data=prep_res.get('protein_data')
                ),
                'scoring_ready': True,
                'scoring_error': None,
                'prefetched_wild_type_bundle': None,
            }

        if isinstance(prefetched_wild_type_bundle, dict):
            stored_key = _extract_reward_cache_key(prefetched_wild_type_bundle)
            if stored_key == reward_cache_key:
                original_profile = deepcopy(
                    prefetched_wild_type_bundle.get("original_profile")
                    or prefetched_wild_type_bundle.get("sanitized_original_profile")
                )
                if not isinstance(original_profile, dict):
                    raise RuntimeError("Prefetched wild-type bundle is missing original_profile.")
                return {
                    'fut_original': _make_resolved_future(original_profile),
                    'scoring_ready': True,
                    'scoring_error': None,
                    'prefetched_wild_type_bundle': _with_reward_cache_key(
                        prefetched_wild_type_bundle,
                        reward_cache_key=reward_cache_key,
                        reward_backend=reward_backend,
                        backend_state=reward_backend_state,
                    ),
                }
            logger.info(
                "Discarding prefetched wild-type bundle due to reward cache key mismatch: stored=%s active=%s",
                stored_key,
                reward_cache_key,
            )

        fut_ori = _submit_scoring_request(
            scoring_seq,
            reward_backend=reward_backend,
            protein_data=prep_res.get('protein_data')
        )
        if not fut_ori:
            logger.error("No sequence provided")
            raise RuntimeError
        return {
            'fut_original': fut_ori,
            'scoring_ready': True,
            'scoring_error': None,
            'prefetched_wild_type_bundle': None,
        }

    async def post_async(self, shared, prep_res, exec_res):
        shared['base_prompt'] = prep_res['base_prompt']
        shared['original_seq'] = prep_res['seq']
        shared['generator_input'] = prep_res['generator_input'].to_dict()
        shared['generator_mode'] = 'code'
        shared['referred_blocks'] = set()
        shared['task_type'] = prep_res["task_type"]
        shared['reward_backend'] = prep_res["reward_backend"]
        shared["reward_backend_state"] = deepcopy(prep_res["reward_backend_state"])
        shared["reward_cache_key"] = prep_res["reward_cache_key"]
        shared['fut_original'] = exec_res['fut_original']
        shared['scoring_ready'] = exec_res.get('scoring_ready', True)
        shared['scoring_error'] = exec_res.get('scoring_error')
        if exec_res.get("prefetched_wild_type_bundle") is not None:
            shared["prefetched_wild_type_bundle"] = exec_res["prefetched_wild_type_bundle"]
        if not prep_res['seq']:
            return "error_no_sequence"


class PrepareWildTypeStructure(AsyncNode):
    """Resolve the original wild-type structure and prepare runtime-only code-exec input."""

    async def prep_async(self, shared):
        fut_original = shared.get("fut_original")
        generator_input = shared.get("generator_input")
        prefetched_wild_type_bundle = shared.get("prefetched_wild_type_bundle")
        resolved_runtime, reward_backend_state = await _resolve_active_task_runtime(
            task_type=shared.get("task_type"),
            reward_backend=shared.get("reward_backend"),
            shared=shared,
        )
        reward_cache_key = str(
            shared.get("reward_cache_key")
            or _build_reward_cache_key(
                (generator_input or {}).get("sequence", ""),
                reward_backend=resolved_runtime.reward_backend,
                backend_state=reward_backend_state,
            )
        )
        if not fut_original:
            raise RuntimeError("No original scoring future available")
        if not generator_input:
            raise RuntimeError("No generator_input available")

        return {
            "fut_original": fut_original,
            "generator_input": generator_input,
            "prefetched_wild_type_bundle": prefetched_wild_type_bundle,
            "task_type": resolved_runtime.task_type,
            "reward_backend": resolved_runtime.reward_backend,
            "backend_capability": resolved_runtime.backend_capability,
            "structure_input_allowed": resolved_runtime.task_adapter.allows_wild_type_structure(
                resolved_runtime.backend_capability
            ),
            "structure_input_required": resolved_runtime.task_adapter.requires_wild_type_structure(
                resolved_runtime.backend_capability
            ),
            "reward_backend_state": reward_backend_state,
            "reward_cache_key": reward_cache_key,
        }

    async def exec_async(self, prep_res):
        bundle = prep_res.get("prefetched_wild_type_bundle")
        reward_backend = _normalize_reward_backend_name(prep_res.get("reward_backend", "stability"))
        reward_cache_key = prep_res["reward_cache_key"]

        if not prep_res.get("structure_input_allowed", False):
            generator_input = deepcopy(prep_res["generator_input"])
            generator_input.pop("wild_type_structure", None)
            return {
                "runtime_generator_input": generator_input,
                "persisted_generator_input": deepcopy(generator_input),
                "wild_type_structure": None,
                "fut_original": prep_res["fut_original"],
                "wild_type_structure_bundle": None,
            }

        if isinstance(bundle, dict):
            stored_key = _extract_reward_cache_key(bundle)
            if stored_key != reward_cache_key:
                logger.info(
                    "Recomputing wild-type structure bundle due to reward cache key mismatch: stored=%s active=%s",
                    stored_key,
                    reward_cache_key,
                )
                bundle = None
            else:
                bundle = _with_reward_cache_key(
                    bundle,
                    reward_cache_key=reward_cache_key,
                    reward_backend=reward_backend,
                    backend_state=prep_res.get("reward_backend_state"),
                )
        if not isinstance(bundle, dict):
            try:
                original_profile = await asyncio.wait_for(
                    asyncio.wrap_future(prep_res["fut_original"]),
                    timeout=500,
                )
            except Exception as exc:
                logger.warning(
                    "Skipping wild-type structure materialization because original scoring failed: %s",
                    exc,
                )
                runtime_generator_input = deepcopy(prep_res["generator_input"])
                persisted_generator_input = deepcopy(prep_res["generator_input"])
                return {
                    "runtime_generator_input": runtime_generator_input,
                    "persisted_generator_input": persisted_generator_input,
                    "wild_type_structure": None,
                    "fut_original": prep_res["fut_original"],
                    "wild_type_structure_bundle": None,
                }

            if original_profile is None:
                logger.info("Structure prediction unavailable - using sequence-only mode")
                runtime_generator_input = deepcopy(prep_res["generator_input"])
                persisted_generator_input = deepcopy(prep_res["generator_input"])
                return {
                    "runtime_generator_input": runtime_generator_input,
                    "persisted_generator_input": persisted_generator_input,
                    "wild_type_structure": None,
                    "fut_original": _make_resolved_future(None),
                    "wild_type_structure_bundle": None,
                }

            bundle = _build_wild_type_bundle_from_original_profile(
                original_profile,
                release_after_use=True,
                original_sequence=prep_res["generator_input"].get("sequence"),
                reward_backend=reward_backend,
                backend_state=prep_res.get("reward_backend_state"),
            )

            if bundle is None:
                logger.info("Structure bundle unavailable - using sequence-only mode")
                runtime_generator_input = deepcopy(prep_res["generator_input"])
                persisted_generator_input = deepcopy(prep_res["generator_input"])
                return {
                    "runtime_generator_input": runtime_generator_input,
                    "persisted_generator_input": persisted_generator_input,
                    "wild_type_structure": None,
                    "fut_original": _make_resolved_future(None),
                    "wild_type_structure_bundle": None,
                }

        runtime_structure = deepcopy(bundle["runtime_structure"])
        sanitized_structure = deepcopy(bundle["sanitized_structure"])

        runtime_generator_input = deepcopy(prep_res["generator_input"])
        runtime_generator_input["wild_type_structure"] = deepcopy(runtime_structure)

        persisted_generator_input = deepcopy(prep_res["generator_input"])
        persisted_generator_input["wild_type_structure"] = deepcopy(sanitized_structure)

        return {
            "runtime_generator_input": runtime_generator_input,
            "persisted_generator_input": persisted_generator_input,
            "wild_type_structure": sanitized_structure,
            "fut_original": _make_resolved_future(deepcopy(bundle["sanitized_original_profile"])),
            "wild_type_structure_bundle": bundle,
        }

    async def post_async(self, shared, prep_res, exec_res):
        shared["generator_input_runtime"] = exec_res["runtime_generator_input"]
        shared["generator_input"] = exec_res["persisted_generator_input"]
        shared["wild_type_structure"] = exec_res["wild_type_structure"]
        shared["fut_original"] = exec_res["fut_original"]
        shared["wild_type_structure_bundle"] = exec_res["wild_type_structure_bundle"]
        shared["reward_cache_key"] = _extract_reward_cache_key(exec_res["wild_type_structure_bundle"])
        shared.pop("prefetched_wild_type_bundle", None)


class RequestMutationsFromProgram(AsyncNode):
    """Execute a local generator program and normalize its mutation output."""

    async def prep_async(self, shared):
        persisted_generator_input = shared.get('generator_input')
        runtime_generator_input = shared.get('generator_input_runtime') or persisted_generator_input
        wild_type_structure_bundle = shared.get("wild_type_structure_bundle")
        if not runtime_generator_input:
            raise RuntimeError("No generator_input available")

        overrides = {
            "mode": shared.get("generator_mode"),
            "backend": shared.get("generator_backend"),
            "active_program_path": shared.get("generator_program_path"),
            "entrypoint": shared.get("generator_entrypoint"),
            "timeout_s": shared.get("generator_timeout_s"),
            "capture_stdout": shared.get("generator_capture_stdout"),
        }
        program = _PROGRAM_REGISTRY.get_active_program(overrides)
        wild_type_structure = runtime_generator_input.get("wild_type_structure") or {}
        structure_path = str(wild_type_structure.get("pdb_path") or "").strip()
        return {
            "generator_input": persisted_generator_input,
            "runtime_generator_input": runtime_generator_input,
            "program": program,
            "config_overrides": overrides,
            "structure_path": structure_path,
            "wild_type_structure_bundle": wild_type_structure_bundle,
        }

    async def exec_async(self, prep_res):
        wild_type_structure_bundle = prep_res.get("wild_type_structure_bundle")
        try:
            result = await execute_generator_program(
                prep_res["program"],
                prep_res["runtime_generator_input"],
                overrides=prep_res["config_overrides"],
            )
            return result
        finally:
            _release_wild_type_bundle(wild_type_structure_bundle)

    async def exec_fallback_async(self, prep_res, exc):
        logger.error(f"Error in RequestMutationsFromProgram: {exc}")
        program = prep_res["program"]
        return {
            "program_id": program.program_id,
            "mutations": [],
            "notes": "",
            "raw_result": None,
            "stdout": "",
            "stderr": "",
            "error": str(exc),
            "exec_time_s": 0.0,
            "valid": False,
        }

    async def post_async(self, shared, prep_res, exec_res):
        if isinstance(exec_res, dict):
            exec_res = type("CodeExecResultProxy", (), exec_res)()

        shared.setdefault('lm_responses', {})
        shared['mutations'] = list(exec_res.mutations or [])
        shared['program_id'] = exec_res.program_id
        shared['generator_program_path'] = prep_res["program"].source_path
        shared['generator_output'] = exec_res.raw_result
        shared['generator_notes'] = exec_res.notes
        shared['generator_metadata'] = dict(getattr(exec_res, "metadata", {}) or {})
        shared['generator_stdout'] = exec_res.stdout
        shared['generator_stderr'] = exec_res.stderr
        shared['generator_error'] = exec_res.error
        shared['activated_blocks'] = list(shared['generator_metadata'].get("activated_blocks") or [])
        shared['selected_block_nodes'] = list(shared['generator_metadata'].get("selected_block_nodes") or [])
        shared['block_execution_trace'] = list(shared['generator_metadata'].get("block_execution_trace") or [])
        shared['block_collision_errors'] = list(shared['generator_metadata'].get("collision_errors") or [])
        shared['generator_input'] = prep_res.get("generator_input")
        shared.pop("generator_input_runtime", None)
        shared['generation_prompt'] = prep_res.get('generator_input')
        shared['lm_responses']['generation'] = (
            format_code_exec_result(exec_res)
            if hasattr(exec_res, "to_dict")
            else json.dumps(
                {
                    "program_id": exec_res.program_id,
                    "mutations": exec_res.mutations,
                    "notes": exec_res.notes,
                    "metadata": getattr(exec_res, "metadata", {}) or {},
                    "error": exec_res.error,
                    "stdout": exec_res.stdout,
                    "stderr": exec_res.stderr,
                    "exec_time_s": exec_res.exec_time_s,
                    "valid": exec_res.valid,
                },
                ensure_ascii=False,
                indent=2,
                default=str,
            )
        )
        referred_blocks = shared['generator_metadata'].get("referred_blocks") or []
        if not referred_blocks:
            referred_blocks = [
                int(mutation["block_id"])
                for mutation in shared['mutations']
                if isinstance(mutation, dict) and mutation.get("block_id") is not None
            ]
        shared['referred_blocks'] = set(int(block_id) for block_id in referred_blocks)

        if not shared['mutations']:
            if _should_export_rosetta_compatibility(
                task_type=shared.get("task_type"),
                reward_backend=shared.get("reward_backend"),
            ):
                shared['stability_results'] = {
                    'ori_stability_score': 0,
                    'mod_stability_score': 0,
                    'ddg': 0,
                }
                shared['energy_profile'] = {
                    'ori_profile_totals': None,
                    'ori_profile_per_residue': None,
                    'mod_profile_totals': None,
                    'mod_profile_per_residue': None,
                }
            else:
                _clear_rosetta_compatibility_shims(shared)
            return "no_mutations_proposed"

class ApplyMutations(AsyncNode):
    """Apply mutations to the sequence and submit for stability calculation"""
    
    async def prep_async(self, shared):
        original_seq = shared.get('original_seq')
        mutations = shared.get('mutations')
        resolved_runtime, _ = await _resolve_active_task_runtime(
            task_type=shared.get("task_type"),
            reward_backend=shared.get("reward_backend"),
            shared=shared,
        )

        if not original_seq:
            raise RuntimeError("No original sequence available")
        if not mutations:
            raise RuntimeError("No mutations available")

        return {
            'original_seq': original_seq,
            'mutations': mutations,
            'scoring_ready': shared.get('scoring_ready', True),
            'scoring_error': shared.get('scoring_error'),
            'task_type': resolved_runtime.task_type,
            'reward_backend': resolved_runtime.reward_backend,
            'backend_capability': resolved_runtime.backend_capability,
            'protein_data': shared.get('protein_data') or {},
        }
    
    async def exec_async(self, prep_res):
        o = apply_mutations(
            prep_res['original_seq'], 
            mutations=prep_res['mutations'], 
        )

        modified_seq=o['modified_seq']
        err_info=o['err_info']
        warning_info=o['warning_info']
        applied_mutation_json=o['applied_json']

        scoring_error = prep_res.get('scoring_error')
        if not prep_res.get('scoring_ready', True):
            exc = RuntimeError(scoring_error or 'Original sequence is not scorable by the scoring backend.')
            return {
                'modified_seq': modified_seq,
                'fut_modified': _make_failed_future(exc),
                'err_info': err_info,
                'warning_info': warning_info,
                'applied_mutation_json': applied_mutation_json,
            }

        try:
            scoring_seq = _normalize_scoring_sequence(
                modified_seq,
                label="Modified",
                reward_backend=prep_res.get('reward_backend', 'stability'),
                backend_capability=prep_res.get("backend_capability"),
            )
        except ValueError as exc:
            logger.warning("Skipping scoring submit for modified sequence: %s", exc)
            return {
                'modified_seq': modified_seq,
                'fut_modified': _make_failed_future(exc),
                'err_info': err_info,
                'warning_info': warning_info,
                'applied_mutation_json': applied_mutation_json,
            }

        fut_modified = _submit_scoring_request(
            scoring_seq,
            reward_backend=prep_res.get('reward_backend', 'stability'),
            protein_data=prep_res.get('protein_data')
        )
        return {
            'modified_seq': scoring_seq,
            'fut_modified': fut_modified,
            'err_info': err_info,
            'warning_info': warning_info,
            'applied_mutation_json': applied_mutation_json,
        }
    
    async def exec_fallback_async(self, prep_res, exc):
        logger.error(f"Error in ApplyMutationsNode: {exc}")
        import traceback
        traceback.print_exc()
        return {
            'modified_seq': prep_res['original_seq'],
            'fut_modified': None,
            'err_info': None,
            'warning_info': None,
            'applied_mutation_json': None,
        }
    
    async def post_async(self, shared, prep_res, exec_res):
        shared.setdefault('_retry_counters', {})
        shared['modified_seq'] = exec_res['modified_seq']
        shared['fut_modified'] = exec_res['fut_modified']
        shared['mutation_err_info']=exec_res['err_info']
        shared['mutation_warning_info']=exec_res['warning_info']
        shared['applied_mutation_json']=exec_res['applied_mutation_json']
        if exec_res['modified_seq']==shared['seq'] :
            logger.warning('seq did not change, retrying...')
            return "error_invalid_mutations"


class CalculateStabilityScores(AsyncNode):
    """Calculate and compare stability scores"""
    
    async def prep_async(self, shared):
        fut_original = shared.get('fut_original')
        fut_modified = shared.get('fut_modified')
        resolved_runtime, reward_backend_state = await _resolve_active_task_runtime(
            task_type=shared.get("task_type"),
            reward_backend=shared.get("reward_backend"),
            shared=shared,
        )
        reward_resolution = _resolve_reward_backend_selection(shared.get("reward_backend") or resolved_runtime.reward_backend)

        return {
            'fut_original': fut_original,
            'fut_modified': fut_modified,
            'original_seq': shared.get('original_seq'),
            'modified_seq': shared.get('modified_seq'),
            'protein_data': shared.get('protein_data') or {},
            'task_type': resolved_runtime.task_type,
            'reward_backend': resolved_runtime.reward_backend,
            'reward_backend_requested': shared.get("reward_backend") or reward_resolution["requested_backend"],
            'reward_backend_resolution': reward_resolution,
            'reward_backend_state': reward_backend_state,
            'provider': resolved_runtime.provider,
            'task_adapter': resolved_runtime.task_adapter,
            'backend_capability': resolved_runtime.backend_capability,
            'objective': resolved_runtime.task_adapter.build_objective(
                reward_backend=resolved_runtime.reward_backend,
                capability=resolved_runtime.backend_capability,
            ),
        }

    async def exec_async(self, prep_res):
        fut_original = prep_res['fut_original']
        fut_modified = prep_res['fut_modified']
        reward_backend = _normalize_reward_backend_name(prep_res.get('reward_backend', 'stability'))

        if not fut_original or not fut_modified:
            raise RuntimeError("Missing stability calculation futures")

        logger.debug("CalculateStabilityScores: backend=%s awaiting futures", reward_backend)
        provider = prep_res['provider']
        adapter = RewardAdapter(provider)
        task_adapter = prep_res['task_adapter']

        try:
            reward_result = await adapter.evaluate_existing_results(
                fut_original,
                fut_modified,
                baseline_sequence=prep_res['original_seq'],
                candidate_sequence=prep_res['modified_seq'],
                protein_data=prep_res['protein_data'],
            )
            task_evaluation = task_adapter.evaluate(reward_result)
            logger.debug(
                "CalculateStabilityScores: backend=%s baseline=%.4f candidate=%.4f delta=%.4f task_success=%s valid=%s",
                reward_backend,
                reward_result.baseline_score,
                reward_result.candidate_score,
                reward_result.delta,
                task_evaluation.success,
                task_evaluation.valid,
            )
            return {
                'reward_result': reward_result,
                'task_evaluation': task_evaluation,
                'calculation_successful': True
            }

        except asyncio.TimeoutError as exc:
            logger.error("CalculateStabilityScores timed out: backend=%s", reward_backend, exc_info=True)
            raise exc
        except Exception as exc:
            logger.error("CalculateStabilityScores failed: backend=%s error=%s", reward_backend, exc, exc_info=True)
            raise exc

    async def exec_fallback_async(self, prep_res, exc):
        reward_backend = _normalize_reward_backend_name(prep_res.get('reward_backend', 'stability'))
        logger.error("CalculateStabilityScores fallback: backend=%s error=%s", reward_backend, exc)
        reward_result = _build_invalid_reward_result(
            str(exc),
            reward_backend=reward_backend,
            backend_state=prep_res.get('reward_backend_state'),
        )
        task_evaluation = prep_res['task_adapter'].evaluate(reward_result)
        return {
                'reward_result': reward_result,
                'task_evaluation': task_evaluation,
                'calculation_successful': False,
                'err': exc
            }

    async def post_async(self, shared, prep_res, exec_res):
        reward_result = exec_res['reward_result']
        task_evaluation = exec_res['task_evaluation']
        objective = dict(prep_res.get('objective') or {})
        serialized_task_evaluation = _serialize_task_evaluation(task_evaluation)
        task_feedback_items = _normalize_task_feedback_items_payload(
            [asdict(item) for item in getattr(task_evaluation, "feedback_items", [])],
            task_evaluation=serialized_task_evaluation,
        )
        evaluation = _build_canonical_evaluation_payload(
            task_evaluation=serialized_task_evaluation,
            task_feedback_items=task_feedback_items,
            reward_result=reward_result,
            task_type=prep_res.get("task_type"),
            reward_backend=prep_res.get("reward_backend"),
        )
        evaluation_summary = _task_summary_from_payload(
            evaluation=evaluation,
            task_evaluation=serialized_task_evaluation,
            reward_result=reward_result,
        )
        shared['reward_result'] = reward_result
        shared['task_evaluation'] = task_evaluation
        shared['evaluation'] = evaluation
        shared['evaluation_signal'] = _evaluation_signal_from_payload(
            evaluation=evaluation,
            objective=objective,
        )
        shared['evaluation_summary'] = evaluation_summary
        shared['reward_summary'] = evaluation_summary
        shared['task_feedback_items'] = task_feedback_items
        shared['task_type'] = prep_res.get('task_type')
        shared['reward_backend'] = prep_res.get('reward_backend')
        shared['reward_backend_state'] = {
            'backend_name': reward_result.backend_name,
            'backend_version': reward_result.backend_version,
            'config_hash': reward_result.config_hash,
        }
        shared['reward_backend_resolution'] = dict(prep_res.get('reward_backend_resolution') or {})
        if shared['reward_backend_resolution']:
            shared['reward_backend_resolution']['provider_backend'] = reward_result.backend_name
            shared['reward_backend_resolution']['task_type'] = prep_res.get('task_type')
        shared['backend_extensions'] = _build_backend_extensions_payload(
            reward_result=reward_result,
            reward_backend_state=shared.get('reward_backend_state'),
            reward_backend_resolution=shared.get('reward_backend_resolution'),
            objective=objective,
            reward_backend=prep_res.get('reward_backend'),
        )
        shared['score_delta'] = evaluation.get('score_delta')
        shared['normalized_score_gain'] = evaluation.get('normalized_score_gain')
        if exec_res['calculation_successful'] and task_evaluation.valid:
            energy_profile = _set_rosetta_compatibility_shims(
                shared,
                reward_result=reward_result,
                evaluation=evaluation,
                objective=objective,
                task_type=prep_res.get('task_type'),
                reward_backend=prep_res.get('reward_backend'),
                valid=True,
            )
            wild_type_bundle = (
                shared.get("wild_type_bundle")
                or shared.get("prefetched_wild_type_bundle")
                or shared.get("runtime_wild_type_bundle")
            )
            shared['task_artifacts'] = _build_task_artifacts_payload(
                task_artifacts=shared.get('task_artifacts'),
                energy_profile=energy_profile,
                wild_type_bundle=wild_type_bundle,
            )
            shared.pop('reward_error', None)
            reward_log_message = _format_reward_backend_log(
                backend_name=reward_result.backend_name,
                baseline_score=reward_result.baseline_score,
                candidate_score=reward_result.candidate_score,
                delta=reward_result.delta,
            )
            if _normalize_reward_backend_name(reward_result.backend_name) == "saprot":
                logger.debug(reward_log_message)
            else:
                logger.info(reward_log_message)
            return None

        shared['reward_error'] = task_evaluation.error or reward_result.error
        energy_profile = _set_rosetta_compatibility_shims(
            shared,
            reward_result=reward_result,
            evaluation=evaluation,
            objective=objective,
            task_type=prep_res.get('task_type'),
            reward_backend=prep_res.get('reward_backend'),
            valid=False,
        )
        shared['task_artifacts'] = _build_task_artifacts_payload(
            task_artifacts=shared.get('task_artifacts'),
            energy_profile=energy_profile,
        )
        logger.warning(
            "CalculateStabilityScores post: calculation failed, error=%s",
            task_evaluation.error or reward_result.error,
        )
        return "error_calculation_failed"

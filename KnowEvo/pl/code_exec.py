from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import time
import traceback
import uuid
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..tasks import get_default_generator_program_path
from .config import Config
from .legacy_compat import warn_legacy_field_read
from .task import get_task_definition, resolve_configured_task_binding


DEFAULT_GENERATOR_MODE = "code"
DEFAULT_GENERATOR_BACKEND = "local_python"
DEFAULT_GENERATOR_ENTRYPOINT = "generate_mutations"
DEFAULT_GENERATOR_TIMEOUT_S = 60.0
DEFAULT_GENERATOR_MAX_CONCURRENT = 4
DEFAULT_GENERATOR_CAPTURE_STDOUT = True
DEFAULT_ALLOWED_MUTATION_TYPES = ("SUB", "DEL", "INS")
TASK_ALLOWED_MUTATION_TYPES: dict[str, tuple[str, ...]] = {}
DEFAULT_PROGRAM_PATH = get_default_generator_program_path("stability")


def _resolve_default_program_path(task_type: str | None = None) -> Path:
    normalized_task_type = str(task_type or "").strip() or None
    if normalized_task_type:
        return get_default_generator_program_path(normalized_task_type)
    binding = resolve_configured_task_binding(
        reward_config=dict(Config.get("reward", {}) or {}),
        default_reward_backend="stability",
    )
    return get_default_generator_program_path(binding.task_type)


def resolve_allowed_mutation_types(task_type: str | None, requested: Any = None) -> list[str]:
    normalized_task_type = str(task_type or "").strip()
    permitted = TASK_ALLOWED_MUTATION_TYPES.get(normalized_task_type, DEFAULT_ALLOWED_MUTATION_TYPES)

    raw_items = requested
    if not raw_items:
        raw_items = permitted
    elif not isinstance(raw_items, (list, tuple, set)):
        raw_items = [raw_items]

    resolved: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        normalized = str(item).strip().upper()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        if normalized in permitted:
            resolved.append(normalized)
    return resolved


@dataclass
class GeneratorInput:
    sample_id: str
    sequence: str
    protein_data: Dict[str, Any]
    hop_index: int
    history: List[Dict[str, Any]] = field(default_factory=list)
    constraints: Dict[str, Any] = field(default_factory=dict)
    objective: Dict[str, Any] = field(default_factory=dict)
    task_artifacts: Dict[str, Any] = field(default_factory=dict)
    wild_type_structure: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return _normalize_generator_input_payload(asdict(self))


@dataclass
class ProgramCandidate:
    program_id: str
    code: str
    source_path: Optional[str] = None
    parent_program_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CodeExecResult:
    program_id: str
    mutations: List[Dict[str, Any]]
    notes: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw_result: Any = None
    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None
    exec_time_s: float = 0.0
    valid: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "program_id": self.program_id,
            "mutations": self.mutations,
            "notes": self.notes,
            "metadata": self.metadata,
            "raw_result": self.raw_result,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "error": self.error,
            "exec_time_s": self.exec_time_s,
            "valid": self.valid,
        }


def resolve_generator_config(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    override_mapping = dict(overrides or {})
    default_program_path = _resolve_default_program_path(override_mapping.get("task_type"))
    config = {
        "mode": DEFAULT_GENERATOR_MODE,
        "backend": DEFAULT_GENERATOR_BACKEND,
        "active_program_path": str(default_program_path),
        "entrypoint": DEFAULT_GENERATOR_ENTRYPOINT,
        "timeout_s": DEFAULT_GENERATOR_TIMEOUT_S,
        "max_concurrent": DEFAULT_GENERATOR_MAX_CONCURRENT,
        "capture_stdout": DEFAULT_GENERATOR_CAPTURE_STDOUT,
    }
    config.update(Config.get("generator", {}) or {})
    if override_mapping:
        for key, value in override_mapping.items():
            if value is not None:
                config[key] = value
    if not config.get("active_program_path"):
        config["active_program_path"] = str(default_program_path)
    return config


def is_code_generator_mode(overrides: Optional[Dict[str, Any]] = None) -> bool:
    return str(resolve_generator_config(overrides).get("mode", DEFAULT_GENERATOR_MODE)).lower() == "code"


def format_code_exec_result(result: CodeExecResult) -> str:
    payload = {
        "program_id": result.program_id,
        "mutations": result.mutations,
        "notes": result.notes,
        "metadata": result.metadata,
        "error": result.error,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "exec_time_s": result.exec_time_s,
        "valid": result.valid,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


class ProgramRegistry:
    def __init__(self, default_program_path: Optional[str] = None):
        self.default_program_path = str(default_program_path or DEFAULT_PROGRAM_PATH)
        self._programs: Dict[str, ProgramCandidate] = {}

    def get_active_program(self, overrides: Optional[Dict[str, Any]] = None) -> ProgramCandidate:
        config = resolve_generator_config(overrides)
        active_program_path = str(config.get("active_program_path") or self.default_program_path)
        return self.register_path(active_program_path)

    def register_path(
        self,
        program_path: str,
        *,
        parent_program_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ProgramCandidate:
        path = Path(program_path).expanduser().resolve()
        code = path.read_text(encoding="utf-8")
        program_id = self._program_id_for_code(code)
        candidate = ProgramCandidate(
            program_id=program_id,
            code=code,
            source_path=str(path),
            parent_program_id=parent_program_id,
            metadata=metadata or {},
        )
        self._programs[program_id] = candidate
        return candidate

    def register_code(
        self,
        code: str,
        *,
        source_path: Optional[str] = None,
        parent_program_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ProgramCandidate:
        program_id = self._program_id_for_code(code)
        candidate = ProgramCandidate(
            program_id=program_id,
            code=code,
            source_path=source_path,
            parent_program_id=parent_program_id,
            metadata=metadata or {},
        )
        self._programs[program_id] = candidate
        return candidate

    def create_child(
        self,
        parent_program_id: Optional[str],
        code: str,
        *,
        source_path: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ProgramCandidate:
        return self.register_code(
            code,
            source_path=source_path,
            parent_program_id=parent_program_id,
            metadata=metadata,
        )

    def get(self, program_id: str) -> ProgramCandidate:
        return self._programs[program_id]

    @staticmethod
    def _program_id_for_code(code: str) -> str:
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        return digest[:16]


class LocalPythonCodeExecutor:
    async def execute(
        self,
        program: ProgramCandidate,
        input_data: GeneratorInput | Dict[str, Any],
        *,
        entrypoint: str,
        timeout_s: float,
        capture_stdout: bool = True,
    ) -> CodeExecResult:
        started_at = time.time()
        runner = lambda: self._execute_sync(
            program=program,
            input_data=_normalize_generator_input_payload(
                input_data.to_dict() if isinstance(input_data, GeneratorInput) else input_data
            ),
            entrypoint=entrypoint,
            capture_stdout=capture_stdout,
        )
        result = runner()
        if result.exec_time_s > timeout_s:
            return CodeExecResult(
                program_id=program.program_id,
                mutations=[],
                error=f"Program timed out after {timeout_s:.1f}s",
                stdout=result.stdout,
                stderr=result.stderr,
                exec_time_s=time.time() - started_at,
                valid=False,
            )
        return result

    def _execute_sync(
        self,
        *,
        program: ProgramCandidate,
        input_data: Dict[str, Any],
        entrypoint: str,
        capture_stdout: bool,
    ) -> CodeExecResult:
        started_at = time.time()
        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()
        module_name = f"KnowEvo_generator_{program.program_id}_{uuid.uuid4().hex}"
        materialized_path: Optional[Path] = None
        try:
            materialized_path = self._materialize_program(program)
            spec = importlib.util.spec_from_file_location(module_name, str(materialized_path))
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load module from {materialized_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module

            stdout_context = redirect_stdout(stdout_buffer) if capture_stdout else redirect_stdout(io.StringIO())
            stderr_context = redirect_stderr(stderr_buffer) if capture_stdout else redirect_stderr(io.StringIO())

            with stdout_context, stderr_context:
                spec.loader.exec_module(module)
                if not hasattr(module, entrypoint):
                    raise AttributeError(f"Program does not define {entrypoint}()")
                result = getattr(module, entrypoint)(input_data)

            mutations, notes, metadata, raw_result = _normalize_program_result(result)
            return CodeExecResult(
                program_id=program.program_id,
                mutations=mutations,
                notes=notes,
                metadata=metadata,
                raw_result=raw_result,
                stdout=stdout_buffer.getvalue(),
                stderr=stderr_buffer.getvalue(),
                exec_time_s=time.time() - started_at,
                valid=True,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            tb = traceback.format_exc()
            stderr = stderr_buffer.getvalue()
            if tb:
                stderr = f"{stderr}\n{tb}".strip() if stderr else tb
            return CodeExecResult(
                program_id=program.program_id,
                mutations=[],
                stdout=stdout_buffer.getvalue(),
                stderr=stderr,
                error=error,
                exec_time_s=time.time() - started_at,
                valid=False,
            )
        finally:
            sys.modules.pop(module_name, None)
            if materialized_path is not None and materialized_path != Path(program.source_path or ""):
                try:
                    materialized_path.unlink(missing_ok=True)
                except Exception:
                    pass

    @staticmethod
    def _materialize_program(program: ProgramCandidate) -> Path:
        source_path = Path(program.source_path).expanduser().resolve() if program.source_path else None
        if source_path and source_path.exists():
            try:
                if source_path.read_text(encoding="utf-8") == program.code:
                    return source_path
            except Exception:
                pass
        temp_dir = source_path.parent if source_path else None
        handle = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            prefix="KnowEvo_generator_",
            delete=False,
            dir=str(temp_dir) if temp_dir else None,
            encoding="utf-8",
        )
        try:
            handle.write(program.code)
        finally:
            handle.close()
        return Path(handle.name)


async def execute_generator_program(
    program: ProgramCandidate,
    input_data: GeneratorInput | Dict[str, Any],
    *,
    overrides: Optional[Dict[str, Any]] = None,
) -> CodeExecResult:
    config = resolve_generator_config(overrides)
    backend = str(config.get("backend", DEFAULT_GENERATOR_BACKEND)).lower()
    if backend != DEFAULT_GENERATOR_BACKEND:
        return CodeExecResult(
            program_id=program.program_id,
            mutations=[],
            error=f"Unsupported generator backend: {backend}",
            valid=False,
        )
    executor = LocalPythonCodeExecutor()
    return await executor.execute(
        program,
        input_data,
        entrypoint=str(config.get("entrypoint", DEFAULT_GENERATOR_ENTRYPOINT)),
        timeout_s=float(config.get("timeout_s", DEFAULT_GENERATOR_TIMEOUT_S)),
        capture_stdout=bool(config.get("capture_stdout", DEFAULT_GENERATOR_CAPTURE_STDOUT)),
    )


def _normalize_generator_input_payload(input_data: Dict[str, Any] | None) -> Dict[str, Any]:
    payload = deepcopy(input_data or {})
    task_artifacts_raw = payload.get("task_artifacts")
    task_artifacts = deepcopy(task_artifacts_raw) if isinstance(task_artifacts_raw, dict) else {}

    legacy_structure = payload.get("wild_type_structure")
    if (
        "wild_type_structure" not in task_artifacts
        and isinstance(legacy_structure, dict)
        and _task_declares_structure_artifacts(payload)
    ):
        warn_legacy_field_read(
            context="code_exec._normalize_generator_input_payload",
            field_name="wild_type_structure",
            replacement="task_artifacts['wild_type_structure']",
        )
        task_artifacts["wild_type_structure"] = deepcopy(legacy_structure)

    payload["task_artifacts"] = task_artifacts

    canonical_structure = task_artifacts.get("wild_type_structure")
    if _should_expose_legacy_structure_alias(payload):
        if isinstance(canonical_structure, dict):
            payload["wild_type_structure"] = deepcopy(canonical_structure)
        elif isinstance(legacy_structure, dict):
            payload["wild_type_structure"] = deepcopy(legacy_structure)
        else:
            payload["wild_type_structure"] = None
    else:
        payload.pop("wild_type_structure", None)

    return payload


def _should_expose_legacy_structure_alias(payload: Dict[str, Any]) -> bool:
    objective = payload.get("objective")
    if not isinstance(objective, dict):
        return False

    available_inputs = objective.get("available_inputs")
    if isinstance(available_inputs, (list, tuple, set)) and "wild_type_structure" in {
        str(item).strip() for item in available_inputs
    }:
        return True

    selectors = (
        objective.get("task_type"),
        objective.get("name"),
        objective.get("reward_backend"),
    )
    normalized = {str(item).strip().lower() for item in selectors if str(item or "").strip()}
    return bool({"stability", "rosetta"} & normalized)


def _task_declares_structure_artifacts(payload: Dict[str, Any]) -> bool:
    objective = payload.get("objective")
    if not isinstance(objective, dict):
        return False

    selectors = (
        objective.get("task_type"),
        objective.get("name"),
    )
    for selector in selectors:
        normalized = str(selector or "").strip().lower()
        if not normalized:
            continue
        if normalized == "rosetta":
            normalized = "stability"
        try:
            definition = get_task_definition(normalized)
        except ValueError:
            continue
        return definition.artifact_policy.declares_wild_type_structure
    return False


def _normalize_program_result(result: Any) -> tuple[List[Dict[str, Any]], str, Dict[str, Any], Any]:
    notes = ""
    metadata: Dict[str, Any] = {}
    raw_result = result

    if isinstance(result, list):
        mutations = _normalize_mutations(result)
        return mutations, notes, metadata, raw_result

    if not isinstance(result, dict):
        raise TypeError("Generator program must return list[dict] or dict")

    notes = str(result.get("notes", "") or "")
    metadata_raw = result.get("metadata") or {}
    if not isinstance(metadata_raw, dict):
        raise TypeError("metadata must be a dict")
    metadata = dict(metadata_raw)
    mutations = _normalize_mutations(result.get("mutations", []))
    return mutations, notes, metadata, raw_result


def _normalize_mutations(mutations: Any) -> List[Dict[str, Any]]:
    if mutations is None:
        return []
    if not isinstance(mutations, list):
        raise TypeError("mutations must be a list")

    normalized: List[Dict[str, Any]] = []
    for idx, mutation in enumerate(mutations):
        if not isinstance(mutation, dict):
            raise TypeError(f"Mutation #{idx} must be a dict")

        mutation_type = mutation.get("type")
        parameters = mutation.get("parameters")
        if mutation_type not in DEFAULT_ALLOWED_MUTATION_TYPES:
            raise ValueError(f"Mutation #{idx} has unsupported type {mutation_type!r}")
        if not isinstance(parameters, dict):
            raise TypeError(f"Mutation #{idx} parameters must be a dict")

        normalized_params = dict(parameters)
        if mutation_type == "SUB":
            _require_keys(normalized_params, idx, "pos", "from", "to")
        elif mutation_type == "DEL":
            _require_keys(normalized_params, idx, "start", "end")
        elif mutation_type == "INS":
            _require_keys(normalized_params, idx, "pos", "seq")

        normalized.append(
            {
                **{key: value for key, value in mutation.items() if key not in {"type", "parameters"}},
                "type": mutation_type,
                "parameters": normalized_params,
            }
        )
    return normalized


def _require_keys(parameters: Dict[str, Any], idx: int, *keys: str) -> None:
    for key in keys:
        if key not in parameters:
            raise ValueError(f"Mutation #{idx} missing parameter {key!r}")

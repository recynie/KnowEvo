"""Prepare revision workspaces and run the configured code agent."""

from __future__ import annotations

import asyncio
import json
import math
import os
import shlex
import shutil
import signal
import sys
import textwrap
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from ..pl.config import Config
from ..pl.revision_task_contract import (
    build_runtime_contract_source,
    resolve_revision_task_binding,
)
from .llm_provider import DEFAULT_ENDPOINTS, provider_connection
from .workspace_evidence import workspace_text, write_cases, write_workspace_json
from .prompts import CODE_AGENT_REVISION_SYSTEM_PROMPT, SKILL_REGISTRY

CODE_AGENT_ARTIFACT_SCHEMA = "KnowEvo/code_agent_revision_workspace.v1"
CODE_AGENT_CONFIG_SCHEMA = CODE_AGENT_ARTIFACT_SCHEMA
CODE_AGENT_CONFIG_KEY = "code_agent"
DEFAULT_SESSION_TIMEOUT_SECONDS = 900.0
BUILTIN_COMMAND = (sys.executable, str(Path(__file__).with_name("revision_cli.py").resolve()))
DEFAULT_REVISION_SKILLS = ("KnowEvo-block-revision",)


class CodeAgentRevisionError(RuntimeError):
    """Raised when the local revision command cannot complete a revision job."""


def _string_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = shlex.split(value)
    return tuple(str(item).strip() for item in value if str(item).strip())


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _safe_filename_token(value: Any, *, fallback: str = "item") -> str:
    token = "".join(ch if str(ch).isalnum() or ch in "._-" else "-" for ch in str(value or ""))
    token = token.strip("-._")
    return token or fallback


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


async def _communicate(proc: asyncio.subprocess.Process, timeout: float) -> tuple[bytes, bytes]:
    try:
        return await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except ProcessLookupError:
            pass
        await proc.communicate()
        raise


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


@dataclass(slots=True, frozen=True)
class CodeAgentRevisionConfig:
    command: tuple[str, ...] = ()
    timeout_seconds: float = DEFAULT_SESSION_TIMEOUT_SECONDS
    backend: str = "subprocess"
    provider: str = "minimax"
    base_url: str = ""
    api_key_env: str = ""
    api_key_header: str = ""
    model: str = "MiniMax-M2.7"
    work_passes: int = 1

    @classmethod
    def from_mapping(cls, mapping: dict[str, Any] | None) -> "CodeAgentRevisionConfig":
        cfg = dict(mapping or {})
        command = _string_tuple(cfg.get("command"))
        if not command:
            command = _string_tuple(os.getenv("KNOWEVO_REVISION_COMMAND"))
        timeout_seconds_raw = cfg.get("timeout_seconds", DEFAULT_SESSION_TIMEOUT_SECONDS)
        try:
            timeout_seconds = float(timeout_seconds_raw)
        except (TypeError, ValueError) as exc:
            raise CodeAgentRevisionError("code_agent.timeout_seconds must be numeric") from exc
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise CodeAgentRevisionError("code_agent.timeout_seconds must be finite and positive")
        work_passes = cfg.get("work_passes", 1)
        if type(work_passes) is not int or work_passes < 1:
            raise CodeAgentRevisionError("code_agent.work_passes must be a positive integer")
        configured_provider = str(cfg.get("provider") or "minimax").strip().lower()
        provider = str(os.getenv("KNOWEVO_PROVIDER") or configured_provider).strip().lower()
        provider_config = cfg if provider == configured_provider else {}
        if not command and provider not in DEFAULT_ENDPOINTS:
            raise CodeAgentRevisionError("Choose code_agent.provider from openai, anthropic, or minimax")
        model = str(os.getenv("KNOWEVO_MODEL") or provider_config.get("model") or "").strip()
        if not model and provider == "minimax":
            model = "MiniMax-M2.7"
        if not command and not model:
            raise CodeAgentRevisionError("Set code_agent.model or KNOWEVO_MODEL to a model ID")
        return cls(
            command=command or BUILTIN_COMMAND,
            timeout_seconds=timeout_seconds,
            model=model,
            provider=provider,
            base_url=str(provider_config.get("base_url") or "").strip(),
            api_key_env=str(provider_config.get("api_key_env") or "").strip(),
            api_key_header=str(provider_config.get("api_key_header") or "").strip(),
            work_passes=work_passes,
        )


@dataclass(slots=True, frozen=True)
class CodeAgentJobPaths:
    job_dir: Path
    workspace_dir: Path
    xdg_dir: Path
    logs_dir: Path
    manifest_path: Path
    context_snapshot_path: Path
    target_block_path: Path
    runtime_contract_path: Path
    self_check_path: Path
    summary_path: Path
    history_summary_path: Path
    case_index_path: Path
    diagnostics_path: Path
    revision_packet_path: Path
    representative_cases_path: Path
    feedback_dir: Path
    auxiliary_feedback_dir: Path
    feedback_detail_dir: Path
    auxiliary_feedback_detail_dir: Path
    report_feedback_dir: Path
    report_auxiliary_dir: Path
    structures_dir: Path
    revision_lineage_dir: Path
    revision_lineage_index_path: Path
    scratch_dir: Path
    output_file: Path
    analysis_output_path: Path
    code_agent_config_path: Path
    prompt_log_path: Path
    messages_log_path: Path
    response_log_path: Path
    session_meta_path: Path
    workspace_status_path: Path
    progress_log_path: Path
    response_live_path: Path
    stdout_log_path: Path
    stderr_log_path: Path


@dataclass(slots=True)
class CodeAgentRevisionRequest:
    job_id: str
    run_id: str
    epoch: int
    batch_label: str
    artifact_stem: str
    run_dir: str | Path
    block_id: int
    block_nid: str
    class_name: str
    mechanism: str
    current_block_code: str
    summary_payload: dict[str, Any]
    context_snapshot: dict[str, Any]
    feedback_batch: list[dict[str, Any]]
    revision_lineage_payload: dict[str, Any] = field(default_factory=dict)
    history_summary_payload: dict[str, Any] = field(default_factory=dict)
    auxiliary_rejected_feedbacks: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class PreparedCodeAgentRevision:
    config: CodeAgentRevisionConfig
    request: CodeAgentRevisionRequest
    paths: CodeAgentJobPaths
    prompt_text: str
    system_prompt: str


@dataclass(slots=True)
class CodeAgentRevisionResult:
    job_id: str
    runner: str
    command: list[str]
    status: str
    response_text: str
    revised_code: str
    workspace_path: str
    output_file: str
    prompt_path: str
    response_path: str
    session_meta_path: str
    process_id: int | None = None
    analysis_file: str = ""

    def debug_payload(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "runner": self.runner,
            "status": self.status,
            "workspace_path": self.workspace_path,
            "output_file": self.output_file,
            "analysis_file": self.analysis_file,
            "process_id": self.process_id,
        }


def build_code_agent_config_payload(config: CodeAgentRevisionConfig) -> dict[str, Any]:
    return {
        "backend": config.backend,
        "artifact_schema": CODE_AGENT_ARTIFACT_SCHEMA,
        "runner": "builtin" if config.command == BUILTIN_COMMAND else "custom",
        "timeout_seconds": config.timeout_seconds,
        "provider": config.provider,
        "model": config.model,
        "work_passes": config.work_passes,
    }


class CodeAgentRevisionBackend:
    def __init__(
        self,
        *,
        repo_root: str | Path | None = None,
        config_mapping: dict[str, Any] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
        self._config_mapping = config_mapping
        self._preflight_cache: dict[str, Any] | None = None

    @property
    def system_prompt(self) -> str:
        return CODE_AGENT_REVISION_SYSTEM_PROMPT

    def load_config(self) -> CodeAgentRevisionConfig:
        mapping = self._config_mapping if self._config_mapping is not None else Config.get(CODE_AGENT_CONFIG_KEY, {})
        return CodeAgentRevisionConfig.from_mapping(mapping)

    def job_paths(self, *, run_dir: str | Path, job_id: str) -> CodeAgentJobPaths:
        base = Path(run_dir).resolve() / "code_agent_jobs" / _safe_filename_token(job_id, fallback="job")
        workspace = base / "workspace"
        xdg_dir = base / "xdg"
        logs_dir = base / "logs"
        evidence_dir = workspace / "evidence"
        details_dir = evidence_dir / "details"
        reports_dir = evidence_dir / "reports"
        structures_dir = evidence_dir / "structures"
        revision_lineage_dir = evidence_dir / "revision_lineage"
        return CodeAgentJobPaths(
            job_dir=base,
            workspace_dir=workspace,
            xdg_dir=xdg_dir,
            logs_dir=logs_dir,
            manifest_path=workspace / "TASK.md",
            context_snapshot_path=workspace / "context_snapshot.json",
            target_block_path=workspace / "src" / "target_block.py",
            runtime_contract_path=workspace / "src" / "runtime_contract.py",
            self_check_path=workspace / "src" / "self_check_revision.py",
            summary_path=evidence_dir / "summary.json",
            history_summary_path=evidence_dir / "history_summary.json",
            case_index_path=evidence_dir / "case_index.json",
            diagnostics_path=evidence_dir / "diagnostics.json",
            revision_packet_path=evidence_dir / "revision_packet.json",
            representative_cases_path=evidence_dir / "representative_cases.json",
            feedback_dir=evidence_dir / "feedback_batch",
            auxiliary_feedback_dir=evidence_dir / "aux_rejected",
            feedback_detail_dir=details_dir / "feedback_batch",
            auxiliary_feedback_detail_dir=details_dir / "aux_rejected",
            report_feedback_dir=reports_dir / "feedback_batch",
            report_auxiliary_dir=reports_dir / "aux_rejected",
            structures_dir=structures_dir,
            revision_lineage_dir=revision_lineage_dir,
            revision_lineage_index_path=revision_lineage_dir / "index.json",
            scratch_dir=workspace / "scratch",
            output_file=workspace / "output" / "revised_block.py",
            analysis_output_path=workspace / "output" / "revision_analysis.md",
            code_agent_config_path=workspace / "code_agent.json",
            prompt_log_path=base / "prompt.md",
            messages_log_path=base / "messages.json",
            response_log_path=base / "response.md",
            session_meta_path=base / "session_meta.json",
            workspace_status_path=workspace / "revision_status.json",
            progress_log_path=logs_dir / "code_agent.progress.jsonl",
            response_live_path=workspace / "output" / "code_agent_live_response.md",
            stdout_log_path=logs_dir / "code_agent.stdout.log",
            stderr_log_path=logs_dir / "code_agent.stderr.log",
        )

    async def preflight(self) -> dict[str, Any]:
        if self._preflight_cache is not None:
            return dict(self._preflight_cache)
        config = self.load_config()
        if config.command == BUILTIN_COMMAND:
            if config.provider != "openai" and not shutil.which("claude"):
                raise CodeAgentRevisionError("Install the claude CLI or set code_agent.command")
            if not shutil.which("bwrap"):
                raise CodeAgentRevisionError("Install bubblewrap (bwrap) for the built-in revision workspace")
            try:
                provider_connection(config.provider, config.base_url, config.api_key_env, config.api_key_header)
            except ValueError as exc:
                raise CodeAgentRevisionError(str(exc)) from exc
        self._preflight_cache = {
            "backend": config.backend,
            "timeout_seconds": config.timeout_seconds,
            "mode": "builtin" if config.command == BUILTIN_COMMAND else "subprocess_command",
        }
        return dict(self._preflight_cache)

    def _write_skills(self, *, paths: CodeAgentJobPaths) -> None:
        for skill_name in DEFAULT_REVISION_SKILLS:
            skill_dir = paths.workspace_dir / ".KnowEvo" / "skills" / skill_name
            skill_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(skill_dir / "SKILL.md", SKILL_REGISTRY[skill_name].strip() + "\n")

    def _build_prompt(self, *, request: CodeAgentRevisionRequest, binding) -> str:
        guidance = "\n".join(
            [
                f"Revise block {request.block_id}:{request.block_nid} for task {binding.task_type}.",
                f"Keep the class name {request.class_name}.",
                "Read TASK.md and evidence/revision_packet.json first.",
                "Write output/revision_analysis.md and output/revised_block.py.",
                "Run python src/self_check_revision.py before returning.",
            ]
        )
        return guidance + "\n"

    def prepare_revision(self, request: CodeAgentRevisionRequest) -> PreparedCodeAgentRevision:
        config = self.load_config()
        binding = resolve_revision_task_binding(request.feedback_batch, request.auxiliary_rejected_feedbacks)
        paths = self.job_paths(run_dir=request.run_dir, job_id=request.job_id)
        for path in (
            paths.job_dir,
            paths.workspace_dir,
            paths.logs_dir,
            paths.feedback_dir,
            paths.auxiliary_feedback_dir,
            paths.feedback_detail_dir,
            paths.auxiliary_feedback_detail_dir,
            paths.report_feedback_dir,
            paths.report_auxiliary_dir,
            paths.structures_dir,
            paths.revision_lineage_dir,
            paths.scratch_dir,
            paths.output_file.parent,
            paths.target_block_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)

        _atomic_write_text(paths.output_file, "")
        _atomic_write_text(paths.analysis_output_path, "")
        _atomic_write_text(paths.target_block_path, textwrap.dedent(request.current_block_code).strip() + "\n")
        _atomic_write_text(
            paths.runtime_contract_path,
            build_runtime_contract_source(class_name=request.class_name, binding=binding),
        )
        shutil.copyfile(Path(__file__).with_name("workspace_check.py"), paths.self_check_path)
        query_path = paths.workspace_dir / "tools" / "evidence_query.py"
        query_path.parent.mkdir(exist_ok=True)
        shutil.copyfile(Path(__file__).with_name("evidence_query.py"), query_path)
        write_workspace_json(paths.summary_path, _jsonable(request.summary_payload), paths.workspace_dir)
        write_workspace_json(paths.history_summary_path, _jsonable(request.history_summary_payload), paths.workspace_dir)
        write_workspace_json(paths.context_snapshot_path, _jsonable(request.context_snapshot), paths.workspace_dir)
        write_cases(paths, request, binding)
        revision_packet = {
            "artifact_schema": CODE_AGENT_ARTIFACT_SCHEMA,
            "task_type": binding.task_type,
            "reward_backend": binding.reward_backend,
            "target": {
                "block_id": request.block_id,
                "block_nid": request.block_nid,
                "class_name": request.class_name,
                "mechanism": request.mechanism,
            },
            "summary": request.summary_payload,
            "case_index_path": str(paths.case_index_path.relative_to(paths.workspace_dir)),
            "diagnostics_path": str(paths.diagnostics_path.relative_to(paths.workspace_dir)),
            "representative_cases_path": str(paths.representative_cases_path.relative_to(paths.workspace_dir)),
            "history_summary_path": str(paths.history_summary_path.relative_to(paths.workspace_dir)),
            "lineage_path": str(paths.revision_lineage_index_path.relative_to(paths.workspace_dir)),
        }
        write_workspace_json(paths.revision_packet_path, _jsonable(revision_packet), paths.workspace_dir)
        self._write_skills(paths=paths)
        _atomic_write_text(paths.code_agent_config_path, json.dumps(build_code_agent_config_payload(config), ensure_ascii=False, indent=2))
        task_brief = self._build_task_brief(request=request, paths=paths, binding=binding)
        _atomic_write_text(paths.manifest_path, task_brief)
        prompt_text = self._build_prompt(request=request, binding=binding)
        _atomic_write_text(paths.prompt_log_path, "# Revision Prompt\n\n" + prompt_text)
        return PreparedCodeAgentRevision(
            config=config,
            request=request,
            paths=paths,
            prompt_text=prompt_text,
            system_prompt=self.system_prompt,
        )

    @staticmethod
    def _build_task_brief(*, request: CodeAgentRevisionRequest, paths: CodeAgentJobPaths, binding) -> str:
        return "\n".join(
            [
                "# KnowEvo Revision Task",
                "",
                f"- task_type: `{binding.task_type}`",
                f"- reward_backend: `{binding.reward_backend}`",
                f"- block: `{request.block_id}:{request.block_nid}`",
                f"- class_name: `{request.class_name}`",
                "",
                "## Required Outputs",
                "- `output/revision_analysis.md`",
                "- `output/revised_block.py`",
                "",
                "## Suggested Read Order",
                "- `.KnowEvo/skills/KnowEvo-block-revision/SKILL.md`",
                "- `src/target_block.py`",
                "- `src/runtime_contract.py`",
                "- `evidence/revision_packet.json`",
                "- `evidence/case_index.json`",
                "",
                "Use `python tools/evidence_query.py` to list cases or select a stored field with `--case CASE_ID --field PATH`.",
                "",
                "## Self Check",
                "- Run `python src/self_check_revision.py` from the workspace before returning.",
                "",
            ]
        )

    def write_session_meta(
        self,
        *,
        request: CodeAgentRevisionRequest,
        paths: CodeAgentJobPaths,
        status: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = _read_json_if_exists(paths.session_meta_path)
        payload.update(
            {
                "job_id": request.job_id,
                "run_id": request.run_id,
                "epoch": request.epoch,
                "batch": request.batch_label,
                "status": status,
                "block_id": request.block_id,
                "block_nid": request.block_nid,
                "class_name": request.class_name,
                "workspace_path": str(paths.workspace_dir),
                "output_file": str(paths.output_file),
                "analysis_output_path": str(paths.analysis_output_path),
                "prompt_path": str(paths.prompt_log_path),
                "response_path": str(paths.response_log_path),
            }
        )
        if extra:
            payload.update(_jsonable(extra))
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        _atomic_write_text(paths.session_meta_path, serialized)
        public_status = {
            name: payload[name] for name in (
                "job_id", "epoch", "batch", "status", "block_id", "block_nid", "class_name",
                "analysis_present", "revised_block_present", "revision_backend", "repair_attempt",
            ) if name in payload
        }
        public_status["output_file"] = paths.output_file.relative_to(paths.workspace_dir).as_posix()
        public_status["analysis_output_path"] = paths.analysis_output_path.relative_to(paths.workspace_dir).as_posix()
        write_workspace_json(paths.workspace_status_path, public_status, paths.workspace_dir)
        return payload

    def _runtime_env(self, base: dict[str, str]) -> dict[str, str]:
        paths = [str(self.repo_root.resolve()), base.get("PYTHONPATH")]
        return {**base, "PYTHONPATH": os.pathsep.join(part for part in paths if part)}

    async def run_workspace_self_check(self, *, paths: CodeAgentJobPaths) -> dict[str, Any]:
        config = self.load_config()
        command = [sys.executable, str(paths.self_check_path)]
        if config.command == BUILTIN_COMMAND:
            from .workspace_tools import workspace_python_command

            command = workspace_python_command(paths.workspace_dir, "src/self_check_revision.py", [])
        proc = await asyncio.create_subprocess_exec(
            *command,
            env=self._runtime_env({key: os.environ[key] for key in (
                "PATH", "LANG", "LC_ALL", "TMPDIR", "TEMP", "SYSTEMROOT"
            ) if key in os.environ}),
            cwd=str(paths.workspace_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=os.name == "posix",
        )
        try:
            stdout_bytes, stderr_bytes = await _communicate(proc, config.timeout_seconds)
        except asyncio.TimeoutError:
            stdout_bytes = b""
            stderr_bytes = b"Self-check timed out"
        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace")
        _atomic_write_text(paths.logs_dir / "self_check.stdout.log", stdout_text)
        _atomic_write_text(paths.logs_dir / "self_check.stderr.log", stderr_text)
        try:
            payload = json.loads(stdout_text) if stdout_text.strip() else {}
        except Exception as exc:
            payload = {"ok": False, "issues": [f"self-check emitted invalid JSON: {type(exc).__name__}: {exc}"]}
        if not isinstance(payload, dict):
            payload = {"ok": False, "issues": ["self-check returned non-object JSON"]}
        issues = [str(item) for item in payload.get("issues") or [] if str(item).strip()]
        if proc.returncode != 0 and not issues:
            issues.append(f"self-check exited with return code {proc.returncode}")
        payload["issues"] = issues
        payload["ok"] = bool(payload.get("ok")) and proc.returncode == 0 and not issues
        write_workspace_json(paths.output_file.parent / "self_check_result.json", payload, paths.workspace_dir)
        return payload

    async def revise(self, prepared: PreparedCodeAgentRevision) -> CodeAgentRevisionResult:
        await self.preflight()
        return await self._revise_once(prepared)

    async def _revise_once(self, prepared: PreparedCodeAgentRevision) -> CodeAgentRevisionResult:
        request = prepared.request
        paths = prepared.paths
        config = prepared.config
        self.write_session_meta(
            request=request,
            paths=paths,
            status="running",
            extra={"revision_backend": config.backend},
        )
        prompt_path = paths.workspace_dir / "prompt.md"
        system_path = paths.workspace_dir / "system_prompt.md"
        _atomic_write_text(prompt_path, workspace_text(prepared.prompt_text, paths.workspace_dir))
        _atomic_write_text(system_path, prepared.system_prompt)
        _atomic_write_text(paths.prompt_log_path, prepared.prompt_text)
        _atomic_write_text(paths.messages_log_path, "[]\n")
        _atomic_write_text(paths.response_live_path, "")
        _atomic_write_text(paths.progress_log_path, "")

        provider_env = {}
        if config.command == BUILTIN_COMMAND:
            endpoint, key, header = provider_connection(config.provider, config.base_url, config.api_key_env, config.api_key_header)
            provider_env = {"KNOWEVO_BASE_URL": endpoint, "KNOWEVO_API_KEY": key, "KNOWEVO_API_KEY_HEADER": header}
        proc = await asyncio.create_subprocess_exec(
            *config.command,
            cwd=str(paths.workspace_dir),
            env=self._runtime_env({
                **os.environ,
                **provider_env,
                "KNOWEVO_REVISION_PROMPT": str(prompt_path),
                "KNOWEVO_REVISION_SYSTEM_PROMPT": str(system_path),
                "KNOWEVO_REVISION_WORKSPACE": str(paths.workspace_dir),
            }),
            start_new_session=os.name == "posix",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_bytes, stderr_bytes = await _communicate(proc, config.timeout_seconds)
        except asyncio.CancelledError:
            self.write_session_meta(request=request, paths=paths, status="cancelled")
            raise
        except asyncio.TimeoutError as exc:
            message = f"Revision command timed out after {config.timeout_seconds:.0f}s."
            _atomic_write_text(paths.stderr_log_path, message + "\n")
            self.write_session_meta(
                request=request,
                paths=paths,
                status="failed",
                extra={"revision_backend": config.backend, "error": message},
            )
            raise CodeAgentRevisionError(message) from exc

        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace")
        _atomic_write_text(paths.stdout_log_path, stdout_text)
        _atomic_write_text(paths.stderr_log_path, stderr_text)
        response_text = stdout_text.strip()
        _atomic_write_text(paths.response_log_path, response_text)
        _atomic_write_text(paths.response_live_path, response_text + ("\n" if response_text else ""))

        if proc.returncode != 0:
            message = f"Revision command exited with return code {proc.returncode}."
            self.write_session_meta(
                request=request,
                paths=paths,
                status="failed",
                extra={"revision_backend": config.backend, "error": message},
            )
            raise CodeAgentRevisionError(message)

        revised_code = paths.output_file.read_text(encoding="utf-8") if paths.output_file.exists() else ""
        analysis_text = paths.analysis_output_path.read_text(encoding="utf-8") if paths.analysis_output_path.exists() else ""
        status = "completed" if revised_code.strip() and analysis_text.strip() else "invalid"
        self.write_session_meta(
            request=request,
            paths=paths,
            status=status,
            extra={
                "revision_backend": config.backend,
                "analysis_present": bool(analysis_text.strip()),
                "revised_block_present": bool(revised_code.strip()),
            },
        )
        return CodeAgentRevisionResult(
            job_id=request.job_id,
            runner=config.backend,
            command=list(config.command),
            status=status,
            response_text=response_text,
            revised_code=revised_code,
            workspace_path=str(paths.workspace_dir),
            output_file=str(paths.output_file),
            analysis_file=str(paths.analysis_output_path),
            prompt_path=str(paths.prompt_log_path),
            response_path=str(paths.response_log_path),
            session_meta_path=str(paths.session_meta_path),
            process_id=proc.pid,
        )


__all__ = [
    "CODE_AGENT_ARTIFACT_SCHEMA",
    "CODE_AGENT_CONFIG_SCHEMA",
    "CodeAgentJobPaths",
    "CodeAgentRevisionBackend",
    "CodeAgentRevisionConfig",
    "CodeAgentRevisionError",
    "CodeAgentRevisionRequest",
    "CodeAgentRevisionResult",
    "PreparedCodeAgentRevision",
    "build_code_agent_config_payload",
]

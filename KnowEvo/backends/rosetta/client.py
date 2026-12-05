from __future__ import annotations

import logging
import socket
import tempfile
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)

_DEFAULT_REQUEST_TIMEOUT = 600
_DEFAULT_PROBE_TIMEOUT = 15
_DEFAULT_PROBE_POLL_INTERVAL = 1.0
_DEFAULT_PROBE_INITIAL_BACKOFF = 10.0
_DEFAULT_PROBE_MAX_BACKOFF = 300.0
_DEFAULT_CONNECT_TIMEOUT = 1.0
_DUMMY_PROBE_SEQUENCE = "ACDEFGHIKLMNPQRSTVWY"
_DEFAULT_SPEED_EWMA_ALPHA = 0.2
_DEFAULT_MIN_THROUGHPUT_RPS = 1.0
_DEFAULT_MAX_INTERCEPT_SECONDS = 60.0
_DEFAULT_IDLE_WAIT_THRESHOLD_SECONDS = 20.0
_DEFAULT_FORCE_DISPATCH_AFTER_SECONDS = 120.0
_DEFAULT_JOB_AGE_BONUS_PER_SECOND = 0.2
_DEFAULT_MAX_JOB_AGE_BONUS_SECONDS = 60.0
_DEFAULT_DISPATCH_POLL_INTERVAL = 0.5
_MIN_ELAPSED_SECONDS = 1e-6
DEFAULT_SERVER_URL = "http://localhost:8000"


def resolve_server_url_selector(
    *,
    server_url: str | None = None,
    server_urls: str | list[str] | tuple[str, ...] | None = None,
) -> str | list[str]:
    if isinstance(server_urls, (list, tuple)):
        parsed = [str(item).strip() for item in server_urls if str(item).strip()]
        if parsed:
            return parsed
    urls_raw = str(server_urls or "").strip()
    if urls_raw:
        parsed = [item.strip() for item in urls_raw.split(",") if item.strip()]
        if parsed:
            return parsed
    if server_url and server_url.strip():
        return server_url.strip()
    return DEFAULT_SERVER_URL


@dataclass
class _ServerState:
    url: str
    throughput_rps_ewma: float
    intercept_seconds_ewma: float
    is_available: bool = True
    is_busy: bool = False
    active_job_id: str | None = None
    next_probe_at: float = 0.0
    probe_backoff: float = _DEFAULT_PROBE_INITIAL_BACKOFF
    last_error: str | None = None
    successful_samples: int = 0
    dispatch_count: int = 0


@dataclass
class _QueuedJob:
    job_id: str
    sequence: str
    return_structure: bool
    future: Future
    enqueue_time: float
    submission_index: int
    retry_count: int = 0


class _StructureMaterializationError(RuntimeError):
    """Raised when the server returns an invalid structure payload."""


class ESMFoldClient:
    def __init__(
        self,
        server_url: str | list[str] = DEFAULT_SERVER_URL,
        device_ids: list[str] | None = None,
        request_timeout: float = _DEFAULT_REQUEST_TIMEOUT,
        probe_timeout: float = _DEFAULT_PROBE_TIMEOUT,
        probe_poll_interval: float = _DEFAULT_PROBE_POLL_INTERVAL,
        probe_initial_backoff: float = _DEFAULT_PROBE_INITIAL_BACKOFF,
        probe_max_backoff: float = _DEFAULT_PROBE_MAX_BACKOFF,
        probe_sequence: str = _DUMMY_PROBE_SEQUENCE,
        speed_ewma_alpha: float = _DEFAULT_SPEED_EWMA_ALPHA,
        min_throughput_rps: float = _DEFAULT_MIN_THROUGHPUT_RPS,
        max_intercept_seconds: float = _DEFAULT_MAX_INTERCEPT_SECONDS,
        initial_server_weights: list[float] | tuple[float, ...] | None = None,
        idle_wait_threshold_seconds: float = _DEFAULT_IDLE_WAIT_THRESHOLD_SECONDS,
        force_dispatch_after_seconds: float = _DEFAULT_FORCE_DISPATCH_AFTER_SECONDS,
        job_age_bonus_per_second: float = _DEFAULT_JOB_AGE_BONUS_PER_SECOND,
        max_job_age_bonus_seconds: float = _DEFAULT_MAX_JOB_AGE_BONUS_SECONDS,
        dispatch_poll_interval: float = _DEFAULT_DISPATCH_POLL_INTERVAL,
    ):
        """
        Client for the ESMFold Server.

        Args:
            server_url: Single URL or list of URLs of ESMFold servers.
            device_ids: Kept for compatibility with ESMFoldManager interface, ignored.
            request_timeout: Timeout for real scoring requests once dispatched to a server.
            probe_timeout: Timeout for dummy recovery probes.
            probe_poll_interval: Frequency for checking whether a down server should be probed again.
            probe_initial_backoff: Initial retry delay for a down server.
            probe_max_backoff: Maximum retry delay for a down server.
            probe_sequence: Dummy sequence used for server recovery probes.
            speed_ewma_alpha: EWMA smoothing factor for online throughput/intercept learning.
            min_throughput_rps: Lower bound for throughput estimates.
            max_intercept_seconds: Upper bound for intercept estimates.
            initial_server_weights: Optional per-server initial throughput weights aligned
                to `server_url` order. Relative weights are multiplied by `min_throughput_rps`.
            idle_wait_threshold_seconds: Max acceptable slowdown before an idle server can be left idle.
            force_dispatch_after_seconds: Queue age after which a job must become dispatchable.
            job_age_bonus_per_second: Aging bonus used to reduce starvation in score comparisons.
            max_job_age_bonus_seconds: Maximum aging bonus applied to a waiting job.
            dispatch_poll_interval: How often the dispatcher re-evaluates aged jobs when
                all current assignments are intentionally deferred.
        """
        if isinstance(server_url, str):
            server_urls = [server_url]
        else:
            server_urls = list(server_url)
        normalized_urls = [url.rstrip("/") for url in server_urls if url and url.strip()]
        if not normalized_urls:
            raise ValueError("At least one Rosetta server URL is required.")
        try:
            normalized_speed_ewma_alpha = float(speed_ewma_alpha)
        except (TypeError, ValueError) as exc:
            raise ValueError("speed_ewma_alpha must be a float in (0, 1].") from exc
        if not 0.0 < normalized_speed_ewma_alpha <= 1.0:
            raise ValueError("speed_ewma_alpha must be a float in (0, 1].")
        try:
            normalized_min_throughput = float(min_throughput_rps)
        except (TypeError, ValueError) as exc:
            raise ValueError("min_throughput_rps must be a positive float.") from exc
        if normalized_min_throughput <= 0.0:
            raise ValueError("min_throughput_rps must be a positive float.")
        try:
            normalized_max_intercept = float(max_intercept_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_intercept_seconds must be a non-negative float.") from exc
        if normalized_max_intercept < 0.0:
            raise ValueError("max_intercept_seconds must be a non-negative float.")
        try:
            normalized_idle_threshold = float(idle_wait_threshold_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("idle_wait_threshold_seconds must be a non-negative float.") from exc
        if normalized_idle_threshold < 0.0:
            raise ValueError("idle_wait_threshold_seconds must be a non-negative float.")
        try:
            normalized_force_dispatch_after = float(force_dispatch_after_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("force_dispatch_after_seconds must be a non-negative float.") from exc
        if normalized_force_dispatch_after < 0.0:
            raise ValueError("force_dispatch_after_seconds must be a non-negative float.")
        try:
            normalized_job_age_bonus_rate = float(job_age_bonus_per_second)
        except (TypeError, ValueError) as exc:
            raise ValueError("job_age_bonus_per_second must be a non-negative float.") from exc
        if normalized_job_age_bonus_rate < 0.0:
            raise ValueError("job_age_bonus_per_second must be a non-negative float.")
        try:
            normalized_max_job_age_bonus = float(max_job_age_bonus_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_job_age_bonus_seconds must be a non-negative float.") from exc
        if normalized_max_job_age_bonus < 0.0:
            raise ValueError("max_job_age_bonus_seconds must be a non-negative float.")
        try:
            normalized_dispatch_poll_interval = float(dispatch_poll_interval)
        except (TypeError, ValueError) as exc:
            raise ValueError("dispatch_poll_interval must be a positive float.") from exc
        if normalized_dispatch_poll_interval <= 0.0:
            raise ValueError("dispatch_poll_interval must be a positive float.")
        if initial_server_weights is None:
            normalized_initial_weights = [1.0] * len(normalized_urls)
        else:
            try:
                normalized_initial_weights = [float(weight) for weight in initial_server_weights]
            except (TypeError, ValueError) as exc:
                raise ValueError("initial_server_weights must contain positive floats.") from exc
            if len(normalized_initial_weights) != len(normalized_urls):
                raise ValueError("initial_server_weights must match the number of server URLs.")
            if any(weight <= 0.0 for weight in normalized_initial_weights):
                raise ValueError("initial_server_weights must contain positive floats.")

        self.server_urls = normalized_urls
        self._request_timeout = request_timeout
        self._probe_timeout = probe_timeout
        self._probe_poll_interval = probe_poll_interval
        self._probe_initial_backoff = probe_initial_backoff
        self._probe_max_backoff = max(probe_initial_backoff, probe_max_backoff)
        self._probe_sequence = probe_sequence
        self._speed_ewma_alpha = normalized_speed_ewma_alpha
        self._min_throughput_rps = normalized_min_throughput
        self._max_intercept_seconds = normalized_max_intercept
        self._idle_wait_threshold_seconds = normalized_idle_threshold
        self._force_dispatch_after_seconds = normalized_force_dispatch_after
        self._job_age_bonus_per_second = normalized_job_age_bonus_rate
        self._max_job_age_bonus_seconds = normalized_max_job_age_bonus
        self._dispatch_poll_interval = normalized_dispatch_poll_interval
        self._initial_server_weights = {
            url: normalized_initial_weights[index]
            for index, url in enumerate(self.server_urls)
        }

        self._server_states = {
            url: _ServerState(
                url=url,
                throughput_rps_ewma=self._clamp_throughput(
                    self._min_throughput_rps * self._initial_server_weights[url]
                ),
                intercept_seconds_ewma=0.0,
                probe_backoff=self._probe_initial_backoff,
            )
            for url in self.server_urls
        }
        self._state_lock = threading.RLock()
        self._state_condition = threading.Condition(self._state_lock)
        self._structure_lock = threading.Lock()
        self._materialized_structures: dict[str, tempfile.TemporaryDirectory] = {}
        self._pending_jobs: dict[str, _QueuedJob] = {}
        self._active_jobs: dict[str, _QueuedJob] = {}
        self._probe_wakeup = threading.Event()
        self._job_counter = 0

        self.executor = ThreadPoolExecutor(max_workers=max(1, len(self.server_urls)))
        self._running = True
        self._dispatcher_thread = threading.Thread(
            target=self._dispatch_loop,
            name="ESMFoldClientDispatcher",
            daemon=True,
        )
        self._dispatcher_thread.start()
        self._probe_thread = threading.Thread(
            target=self._probe_loop,
            name="ESMFoldClientProbe",
            daemon=True,
        )
        self._probe_thread.start()

        if device_ids:
            logger.info(
                "ESMFoldClient initialized. 'device_ids' %s are ignored in Client-Server mode.",
                device_ids,
            )
        logger.info(
            "ESMFoldClient using %d server(s): %s; initial_throughput_rps_floor=%.2f initial_weights=%s",
            len(self.server_urls),
            self.server_urls,
            self._min_throughput_rps,
            [self._initial_server_weights[url] for url in self.server_urls],
        )

    @staticmethod
    def _summarize_exception(exc: Exception) -> str:
        if isinstance(exc, requests.exceptions.HTTPError):
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code is not None:
                return f"HTTPError(status={status_code})"
        if isinstance(exc, OSError):
            errno_value = getattr(exc, "errno", None)
            if errno_value is not None:
                return f"{exc.__class__.__name__}(errno={errno_value})"
        return exc.__class__.__name__

    @staticmethod
    def _redacted_label(index: int) -> str:
        return f"endpoint#{index + 1}"

    def describe_server_pool(self, *, redact_urls: bool = True) -> str:
        now = time.monotonic()
        with self._state_lock:
            snapshots = list(self._server_states.items())

        parts: list[str] = []
        for index, (url, state) in enumerate(snapshots):
            label = self._redacted_label(index) if redact_urls else url
            if not state.is_available:
                status = "down"
            elif state.is_busy:
                status = "busy"
            else:
                status = "idle"
            status_bits = [status]
            active_job_id = state.active_job_id or "-"
            status_bits.append(f"active_job={active_job_id}")
            if not state.is_available and state.next_probe_at > now:
                status_bits.append(f"next_probe_in={max(0.0, state.next_probe_at - now):.1f}s")
            status_bits.append(f"throughput_rps={state.throughput_rps_ewma:.2f}")
            status_bits.append(f"intercept_s={state.intercept_seconds_ewma:.3f}")
            if state.last_error:
                status_bits.append(f"last_error={state.last_error}")
            parts.append(f"{label}[{', '.join(status_bits)}]")
        return "; ".join(parts)

    @staticmethod
    def _resolve_host_port(server_url: str) -> tuple[str, int]:
        parsed = urlparse(server_url)
        host = parsed.hostname
        if not host:
            raise ValueError("missing hostname")
        if parsed.port is not None:
            port = parsed.port
        elif parsed.scheme == "https":
            port = 443
        else:
            port = 80
        return host, port

    def probe_connectivity(self, timeout: float = _DEFAULT_CONNECT_TIMEOUT) -> list[dict[str, str | bool]]:
        results: list[dict[str, str | bool]] = []
        for server_url in self.server_urls:
            try:
                host, port = self._resolve_host_port(server_url)
                with socket.create_connection((host, port), timeout=timeout):
                    results.append({"url": server_url, "reachable": True, "error": ""})
            except Exception as exc:
                results.append(
                    {
                        "url": server_url,
                        "reachable": False,
                        "error": self._summarize_exception(exc),
                    }
                )
        return results

    def assert_any_server_reachable(self, timeout: float = _DEFAULT_CONNECT_TIMEOUT) -> None:
        connectivity = self.probe_connectivity(timeout=timeout)
        if any(bool(item["reachable"]) for item in connectivity):
            return

        connectivity_summary = "; ".join(
            f"{self._redacted_label(index)}={item['error'] or 'unreachable'}"
            for index, item in enumerate(connectivity)
        )
        raise RuntimeError(
            "No reachable Rosetta servers detected. "
            f"Connectivity: {connectivity_summary}. "
            f"Runtime pool: {self.describe_server_pool(redact_urls=True)}. "
            "Start a scoring server with `conda run -n KnowEvo python KnowEvo/rosetta/server.py` "
            "or point `SERVER_URL`/`SERVER_URLS` at a reachable endpoint."
        )

    def _materialize_structure_payload(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise _StructureMaterializationError("Server returned a non-dict structure payload.")

        pdb_format = str(payload.get("format") or "").strip().lower()
        pdb_text = payload.get("pdb_text")
        source = str(payload.get("source") or "esmfold").strip() or "esmfold"
        sequence_hash = str(payload.get("sequence_hash") or "").strip()
        if pdb_format != "pdb":
            raise _StructureMaterializationError(f"Unsupported structure format from server: {pdb_format!r}")
        if not isinstance(pdb_text, str) or not pdb_text.strip():
            raise _StructureMaterializationError("Server returned an empty PDB payload.")
        if not sequence_hash:
            raise _StructureMaterializationError("Server omitted structure sequence_hash.")

        temp_dir = tempfile.TemporaryDirectory(prefix="KnowEvo_wt_pdb_")
        pdb_path = f"{temp_dir.name}/{sequence_hash}.pdb"
        try:
            with open(pdb_path, "w", encoding="utf-8") as handle:
                handle.write(pdb_text)
        except Exception:
            temp_dir.cleanup()
            raise

        with self._structure_lock:
            self._materialized_structures[pdb_path] = temp_dir

        return {
            "format": "pdb",
            "pdb_path": pdb_path,
            "source": source,
            "sequence_hash": sequence_hash,
        }

    def _normalize_response_payload(self, payload: dict, *, return_structure: bool) -> dict:
        if not isinstance(payload, dict):
            raise _StructureMaterializationError("Server returned a non-dict scoring payload.")

        normalized = dict(payload)
        if not return_structure:
            normalized["structure"] = None
            return normalized

        structure_payload = normalized.get("structure")
        if structure_payload is None:
            raise _StructureMaterializationError(
                "Rosetta server did not return a structure payload for return_structure=True."
            )
        normalized["structure"] = self._materialize_structure_payload(structure_payload)
        return normalized

    def _clamp_throughput(self, throughput_rps: float) -> float:
        return max(float(throughput_rps), self._min_throughput_rps)

    def _clamp_intercept(self, intercept_seconds: float) -> float:
        return min(max(float(intercept_seconds), 0.0), self._max_intercept_seconds)

    def _time_request(self, fn, *args, **kwargs) -> tuple[dict, float]:
        started_at = time.monotonic()
        result = fn(*args, **kwargs)
        elapsed_seconds = max(time.monotonic() - started_at, _MIN_ELAPSED_SECONDS)
        return result, elapsed_seconds

    def _estimate_service_seconds_locked(self, server_url: str, sequence_length: int) -> float:
        state = self._server_states[server_url]
        throughput_rps = self._clamp_throughput(state.throughput_rps_ewma)
        intercept_seconds = self._clamp_intercept(state.intercept_seconds_ewma)
        return intercept_seconds + (float(sequence_length) / throughput_rps)

    def _record_server_success(self, server_url: str, sequence_length: int, elapsed_seconds: float) -> None:
        with self._state_condition:
            state = self._server_states[server_url]
            current_intercept = self._clamp_intercept(state.intercept_seconds_ewma)
            effective_elapsed = max(float(elapsed_seconds), _MIN_ELAPSED_SECONDS)
            observed_throughput = self._clamp_throughput(
                float(sequence_length) / max(effective_elapsed - current_intercept, _MIN_ELAPSED_SECONDS)
            )
            current_throughput_guess = self._clamp_throughput(state.throughput_rps_ewma)
            observed_intercept = self._clamp_intercept(
                max(0.0, effective_elapsed - (float(sequence_length) / current_throughput_guess))
            )
            previous_throughput = state.throughput_rps_ewma
            previous_intercept = state.intercept_seconds_ewma
            state.throughput_rps_ewma = self._clamp_throughput(
                (self._speed_ewma_alpha * observed_throughput)
                + ((1.0 - self._speed_ewma_alpha) * state.throughput_rps_ewma)
            )
            state.intercept_seconds_ewma = self._clamp_intercept(
                (self._speed_ewma_alpha * observed_intercept)
                + ((1.0 - self._speed_ewma_alpha) * state.intercept_seconds_ewma)
            )
            state.successful_samples += 1
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Rosetta server profile updated url=%s seq_len=%d elapsed_s=%.3f observed_throughput_rps=%.2f observed_intercept_s=%.3f prev_throughput_rps=%.2f new_throughput_rps=%.2f prev_intercept_s=%.3f new_intercept_s=%.3f samples=%d",
                    server_url,
                    sequence_length,
                    effective_elapsed,
                    observed_throughput,
                    observed_intercept,
                    previous_throughput,
                    state.throughput_rps_ewma,
                    previous_intercept,
                    state.intercept_seconds_ewma,
                    state.successful_samples,
                )

    def _post_predict(self, sequence: str, server_url: str, timeout: float) -> dict:
        response = requests.post(
            f"{server_url}/predict",
            json={"sequence": sequence},
            timeout=timeout,
        )
        response.raise_for_status()
        return self._normalize_response_payload(response.json(), return_structure=False)

    def _post_structure(self, sequence: str, server_url: str, timeout: float) -> dict:
        response = requests.post(
            f"{server_url}/structure",
            json={"sequence": sequence},
            timeout=timeout,
        )
        response.raise_for_status()
        return self._normalize_response_payload(response.json(), return_structure=True)

    def _is_server_down_error(self, exc: Exception) -> bool:
        if isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.Timeout)):
            return True
        if isinstance(exc, requests.exceptions.HTTPError):
            status_code = exc.response.status_code if exc.response is not None else None
            return status_code is None or status_code >= 500
        return isinstance(exc, ValueError)

    def _mark_server_down(self, server_url: str, exc: Exception) -> None:
        now = time.monotonic()
        with self._state_condition:
            state = self._server_states[server_url]
            state.last_error = self._summarize_exception(exc)
            state.is_available = False
            state.is_busy = False
            state.active_job_id = None
            state.next_probe_at = now + self._probe_initial_backoff
            state.probe_backoff = self._probe_initial_backoff
            self._state_condition.notify_all()
        logger.warning(
            "Rosetta server marked down: %s; probe in %.1fs; error=%s",
            server_url,
            self._probe_initial_backoff,
            exc,
        )
        self._probe_wakeup.set()

    def _mark_server_healthy(self, server_url: str) -> None:
        with self._state_condition:
            state = self._server_states[server_url]
            state.is_available = True
            state.is_busy = False
            state.active_job_id = None
            state.next_probe_at = 0.0
            state.probe_backoff = self._probe_initial_backoff
            state.last_error = None
            self._state_condition.notify_all()
        logger.info("Rosetta server restored: %s", server_url)

    def _schedule_next_probe(self, server_url: str, exc: Exception) -> None:
        now = time.monotonic()
        with self._state_condition:
            state = self._server_states[server_url]
            current_backoff = state.probe_backoff
            state.last_error = self._summarize_exception(exc)
            state.next_probe_at = now + current_backoff
            state.probe_backoff = min(self._probe_max_backoff, max(current_backoff * 2, self._probe_initial_backoff))
            self._state_condition.notify_all()
        logger.warning(
            "Rosetta probe failed for %s; next probe in %.1fs; error=%s",
            server_url,
            current_backoff,
            exc,
        )

    def _probe_due_servers(self) -> list[str]:
        now = time.monotonic()
        with self._state_lock:
            return [
                url
                for url, state in self._server_states.items()
                if not state.is_available and state.next_probe_at <= now
            ]

    def _probe_server(self, server_url: str) -> None:
        try:
            self._post_predict(
                sequence=self._probe_sequence,
                server_url=server_url,
                timeout=self._probe_timeout,
            )
        except Exception as exc:
            if not self._running:
                return
            self._schedule_next_probe(server_url, exc)
            return
        self._mark_server_healthy(server_url)

    def _probe_loop(self) -> None:
        while self._running:
            due_servers = self._probe_due_servers()
            for server_url in due_servers:
                if not self._running:
                    break
                self._probe_server(server_url)
            self._probe_wakeup.wait(timeout=self._probe_poll_interval)
            self._probe_wakeup.clear()

    def _estimate_best_service_across_available_locked(self, sequence_length: int) -> float:
        available_servers = [
            url
            for url, state in self._server_states.items()
            if state.is_available
        ]
        if not available_servers:
            return float("inf")
        return min(
            self._estimate_service_seconds_locked(server_url, sequence_length)
            for server_url in available_servers
        )

    def _job_age_bonus(self, age_seconds: float) -> float:
        return min(self._max_job_age_bonus_seconds, max(0.0, age_seconds) * self._job_age_bonus_per_second)

    def _score_assignment_locked(
        self,
        server_url: str,
        job: _QueuedJob,
        now: float,
    ) -> tuple[float, float] | None:
        sequence_length = len(job.sequence)
        service_seconds = self._estimate_service_seconds_locked(server_url, sequence_length)
        best_service_seconds = self._estimate_best_service_across_available_locked(sequence_length)
        wait_age = max(0.0, now - job.enqueue_time)
        age_bonus = self._job_age_bonus(wait_age)
        idle_gap = max(0.0, service_seconds - best_service_seconds)
        allowed_idle_gap = max(0.0, self._idle_wait_threshold_seconds - age_bonus)
        if wait_age < self._force_dispatch_after_seconds and idle_gap > allowed_idle_gap:
            return None
        score = service_seconds - age_bonus
        return score, service_seconds

    def _format_job_snapshot(self, job: _QueuedJob, *, now: float) -> str:
        wait_age = max(0.0, now - job.enqueue_time)
        return (
            f"job_id={job.job_id} seq_len={len(job.sequence)} "
            f"return_structure={job.return_structure} wait_s={wait_age:.3f} "
            f"retry_count={job.retry_count} submission_index={job.submission_index}"
        )

    def _select_next_assignment_locked(self) -> tuple[str, _QueuedJob] | None:
        idle_servers = [
            url
            for url in self.server_urls
            if self._server_states[url].is_available and not self._server_states[url].is_busy
        ]
        if not idle_servers or not self._pending_jobs:
            return None

        now = time.monotonic()
        best_assignment: tuple[
            tuple[float, float, float, int, int, int],
            str,
            _QueuedJob,
        ] | None = None
        pending_jobs = list(self._pending_jobs.values())
        for server_order, server_url in enumerate(idle_servers):
            for job in pending_jobs:
                score_data = self._score_assignment_locked(server_url, job, now)
                if score_data is None:
                    continue
                score, service_seconds = score_data
                dispatch_count = self._server_states[server_url].dispatch_count
                ranking = (
                    score,
                    service_seconds,
                    job.enqueue_time,
                    len(job.sequence),
                    job.submission_index,
                    dispatch_count,
                )
                if best_assignment is None or ranking < best_assignment[0]:
                    best_assignment = (ranking, server_url, job)
        if best_assignment is None:
            return None
        return best_assignment[1], best_assignment[2]

    def _dispatch_wait_timeout_locked(self) -> float | None:
        if not self._pending_jobs:
            return None
        if not any(
            state.is_available and not state.is_busy for state in self._server_states.values()
        ):
            return None
        return self._dispatch_poll_interval

    def _claim_dispatches_locked(self) -> list[tuple[str, _QueuedJob]]:
        dispatches: list[tuple[str, _QueuedJob]] = []
        while True:
            assignment = self._select_next_assignment_locked()
            if assignment is None:
                break
            server_url, job = assignment
            state = self._server_states[server_url]
            state.is_busy = True
            state.active_job_id = job.job_id
            state.dispatch_count += 1
            self._pending_jobs.pop(job.job_id, None)
            self._active_jobs[job.job_id] = job
            dispatches.append((server_url, job))
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Rosetta dispatcher assigned %s to %s throughput_rps=%.2f intercept_s=%.3f pending_jobs=%d",
                    self._format_job_snapshot(job, now=time.monotonic()),
                    server_url,
                    state.throughput_rps_ewma,
                    state.intercept_seconds_ewma,
                    len(self._pending_jobs),
                )
        return dispatches

    def _fail_exhausted_jobs_locked(self) -> None:
        """Fail any pending jobs that have exhausted all available servers."""
        if not self._pending_jobs:
            return
        n_servers = len(self._server_states)
        has_available = any(state.is_available for state in self._server_states.values())
        if has_available:
            return
        pool_status = self.describe_server_pool(redact_urls=True)
        exhausted = [
            job for job in self._pending_jobs.values()
            if job.retry_count >= n_servers
        ]
        for job in exhausted:
            del self._pending_jobs[job.job_id]
            if not job.future.done():
                job.future.set_exception(
                    RuntimeError(
                        f"No healthy Rosetta servers available after trying all "
                        f"{n_servers} server(s). "
                        f"Pool status: {pool_status}"
                    )
                )

    def _dispatch_loop(self) -> None:
        while True:
            with self._state_condition:
                while self._running:
                    dispatches = self._claim_dispatches_locked()
                    if dispatches:
                        break
                    self._fail_exhausted_jobs_locked()
                    self._state_condition.wait(timeout=self._dispatch_wait_timeout_locked())
                if not self._running and not self._active_jobs:
                    break
                if not self._running and not self._pending_jobs:
                    dispatches = []
                if not self._running and not dispatches and not self._active_jobs:
                    break
            for server_url, job in dispatches:
                self.executor.submit(self._run_server_job, server_url, job)
            if not self._running and not dispatches:
                break

    def _run_server_job(self, server_url: str, job: _QueuedJob) -> None:
        sequence_length = len(job.sequence)
        try:
            if job.return_structure:
                result, elapsed_seconds = self._time_request(
                    self._post_structure,
                    sequence=job.sequence,
                    server_url=server_url,
                    timeout=self._request_timeout,
                )
            else:
                result, elapsed_seconds = self._time_request(
                    self._post_predict,
                    sequence=job.sequence,
                    server_url=server_url,
                    timeout=self._request_timeout,
                )
            self._record_server_success(server_url, sequence_length, elapsed_seconds)
            self._complete_job(server_url, job, result=result, exc=None, requeue=False)
        except Exception as exc:
            if self._is_server_down_error(exc):
                self._mark_server_down(server_url, exc)
                self._complete_job(server_url, job, result=None, exc=exc, requeue=self._running)
                logger.warning(
                    "Rosetta server %s failed for %s; requeue=%s",
                    server_url,
                    self._format_job_snapshot(job, now=time.monotonic()),
                    self._running,
                )
                return
            logger.error(
                "Rosetta server request failed without failover for %s (%s): %s",
                server_url,
                self._format_job_snapshot(job, now=time.monotonic()),
                exc,
            )
            self._complete_job(server_url, job, result=None, exc=exc, requeue=False)

    def _complete_job(
        self,
        server_url: str,
        job: _QueuedJob,
        *,
        result: dict | None,
        exc: Exception | None,
        requeue: bool,
    ) -> None:
        with self._state_condition:
            self._active_jobs.pop(job.job_id, None)
            state = self._server_states[server_url]
            if state.active_job_id == job.job_id:
                state.active_job_id = None
            if state.is_available:
                state.is_busy = False
            exhausted_all_servers = requeue and job.retry_count >= len(self._server_states)
            if requeue and self._running and not exhausted_all_servers:
                job.retry_count += 1
                self._pending_jobs[job.job_id] = job
            else:
                if exc is not None:
                    if not job.future.done():
                        if exhausted_all_servers:
                            pool_status = self.describe_server_pool(redact_urls=True)
                            job.future.set_exception(
                                RuntimeError(
                                    f"No healthy Rosetta servers available after trying all "
                                    f"{len(self._server_states)} server(s). "
                                    f"Pool status: {pool_status}"
                                )
                            )
                        else:
                            job.future.set_exception(exc)
                else:
                    if not job.future.done():
                        job.future.set_result(result)
            self._state_condition.notify_all()

    def submit_prompt(self, sequence: str, return_structure: bool = False) -> Future:
        """
        Submit a sequence for stability calculation.

        Returns:
            concurrent.futures.Future: A future that resolves to the result dict
            (stability_score, totals, per_residue) or raises an exception.
        """
        if not self._running:
            raise RuntimeError("ESMFoldClient is closed.")
        future: Future = Future()
        sequence_text = str(sequence)
        with self._state_condition:
            job = _QueuedJob(
                job_id=uuid.uuid4().hex,
                sequence=sequence_text,
                return_structure=bool(return_structure),
                future=future,
                enqueue_time=time.monotonic(),
                submission_index=self._job_counter,
            )
            self._job_counter += 1
            self._pending_jobs[job.job_id] = job
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Rosetta job enqueued %s pending_jobs=%d",
                    self._format_job_snapshot(job, now=time.monotonic()),
                    len(self._pending_jobs),
                )
            self._state_condition.notify_all()
        return future

    def submit_structure(self, sequence: str) -> Future:
        """
        Submit a sequence to resolve and materialize its wild-type structure.

        Returns:
            concurrent.futures.Future: A future resolving to the original scoring payload
            plus a materialized `structure` entry containing `pdb_path`.
        """
        if not self._running:
            raise RuntimeError("ESMFoldClient is closed.")
        return self.submit_prompt(sequence, return_structure=True)

    def release_structure(self, pdb_path: str) -> None:
        path = str(pdb_path or "").strip()
        if not path:
            return

        with self._structure_lock:
            temp_dir = self._materialized_structures.pop(path, None)
        if temp_dir is None:
            return

        temp_dir.cleanup()

    def close(self, remove_pdb_cache: bool = False):
        """
        Close the client and shutdown the thread pool.

        Args:
            remove_pdb_cache: Kept for compatibility, ignored as cache is on server.
        """
        del remove_pdb_cache
        if not self._running:
            logger.info("ESMFoldClient closed.")
            return
        self._running = False
        with self._state_condition:
            pending_jobs = list(self._pending_jobs.values())
            self._pending_jobs.clear()
            for job in pending_jobs:
                if not job.future.done():
                    job.future.set_exception(RuntimeError("ESMFoldClient is closed."))
            self._state_condition.notify_all()
        self._probe_wakeup.set()
        self._dispatcher_thread.join(timeout=max(1.0, self._request_timeout))
        self._probe_thread.join(timeout=max(1.0, self._probe_timeout))
        self.executor.shutdown(wait=True)
        with self._structure_lock:
            remaining = list(self._materialized_structures.items())
            self._materialized_structures.clear()
        for _pdb_path, temp_dir in remaining:
            temp_dir.cleanup()
        logger.info("ESMFoldClient closed.")

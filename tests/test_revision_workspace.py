import asyncio
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

from KnowEvo.agent.code_agent_revision import (
    CodeAgentRevisionBackend,
    CodeAgentRevisionRequest,
)


def request(folder):
    report = folder / "report.md"
    report.write_text("Prior analysis.", encoding="utf-8")
    example = {
        "task_type": "solubility",
        "reward_backend": "saprot",
        "task_evaluation": {"success": True},
        "action_label": "improved",
        "sample_id": "sample-a",
        "report_path": str(report),
    }
    return CodeAgentRevisionRequest(
        job_id="job", run_id="sample-run", epoch=1, batch_label="batch", artifact_stem="sample",
        run_dir=folder, block_id=0, block_nid="node", class_name="Fixture", mechanism="fixture",
        current_block_code="class Fixture: pass", summary_payload={}, context_snapshot={},
        revision_lineage_payload={"entries": [{"analysis_path": str(report), "child_nid": "node"}]},
        feedback_batch=[example] * 9,
        auxiliary_rejected_feedbacks=[dict(example, sample_id="sample-b", task_evaluation={"success": False})],
    )


def test_queued_status_before_workspace_preparation(tmp_path):
    backend = CodeAgentRevisionBackend(config_mapping={"command": [sys.executable]})
    req = request(tmp_path)
    paths = backend.job_paths(run_dir=req.run_dir, job_id=req.job_id)

    backend.write_session_meta(request=req, paths=paths, status="queued")
    assert json.loads(paths.session_meta_path.read_text())["status"] == "queued"
    assert json.loads(paths.workspace_status_path.read_text())["status"] == "queued"

    backend.prepare_revision(req)
    assert json.loads(paths.workspace_status_path.read_text())["status"] == "queued"


def test_export_and_query(tmp_path):
    backend = CodeAgentRevisionBackend(config_mapping={"command": [sys.executable]})
    paths = backend.prepare_revision(request(tmp_path)).paths
    workspace = paths.workspace_dir
    lineage = json.loads(paths.revision_lineage_index_path.read_text())
    assert lineage["entry_count"] == 1
    assert (workspace / lineage["entries"][0]["analysis_relpath"]).read_text() == "Prior analysis."
    cases = json.loads(paths.representative_cases_path.read_text())["cases"]
    assert any(row["source"] == "auxiliary" for row in cases)
    assert all((workspace / row["case_path"]).is_file() for row in cases)
    diagnostics = json.loads(paths.diagnostics_path.read_text())
    assert diagnostics["source_counts"] == {"feedback": 9, "auxiliary": 1}
    detail = json.loads((workspace / cases[0]["detail_path"]).read_text())
    assert (workspace / detail["report_path"]).read_text() == "Prior analysis."
    result = subprocess.run(
        [sys.executable, "tools/evidence_query.py", "--case", "feedback-001", "--field", "task_evaluation.success"],
        cwd=workspace, capture_output=True, text=True, check=True,
    )
    assert json.loads(result.stdout) is True


def test_retry_receives_current_prompts(tmp_path):
    runner = tmp_path / "read prompts.py"
    runner.write_text(
        "from pathlib import Path\nimport os\n"
        'def read(key): return Path(os.environ[key]).read_text()\n'
        'Path("output/revised_block.py").write_text(read("KNOWEVO_REVISION_PROMPT"))\n'
        'Path("output/revision_analysis.md").write_text(read("KNOWEVO_REVISION_SYSTEM_PROMPT"))',
        encoding="utf-8",
    )
    backend = CodeAgentRevisionBackend(config_mapping={"command": [sys.executable, str(runner)]})
    prepared = backend.prepare_revision(request(tmp_path))
    result = asyncio.run(backend.revise(replace(prepared, prompt_text="updated", system_prompt="system")))
    assert result.revised_code == "updated"
    assert Path(result.analysis_file).read_text() == "system"


def test_class_name_alone_fails_self_check(tmp_path):
    backend = CodeAgentRevisionBackend(config_mapping={"command": [sys.executable]})
    prepared = backend.prepare_revision(request(tmp_path))
    prepared.paths.output_file.write_text(prepared.request.current_block_code, encoding="utf-8")
    result = asyncio.run(backend.run_workspace_self_check(paths=prepared.paths))
    assert result["ok"] is False
    assert any("condition()" in issue for issue in result["issues"])


NOOP_BLOCK = """class Fixture:
    mechanism = 'test fixture'
    def condition(self, info):
        self.record_trajectory('condition_features', data={'count': 1})
        self.record_trajectory('condition_decision', data={'accepted': True})
        return 1.0
    def action(self, info, sequence):
        self.record_trajectory('action_ranking', data={'count': 0})
        self.record_trajectory('action_noop', data={'count': 0})
        return []
"""


def test_task_fixtures_run_on_a_valid_noop_block(tmp_path):
    backend = CodeAgentRevisionBackend(config_mapping={"command": [sys.executable]})
    prepared = backend.prepare_revision(request(tmp_path))
    prepared.paths.output_file.write_text(NOOP_BLOCK, encoding="utf-8")
    result = asyncio.run(backend.run_workspace_self_check(paths=prepared.paths))
    assert result["ok"], result["issues"]
    assert result["evaluated_cases"]


def test_workspace_exports_relative_paths_and_excludes_command_arguments(tmp_path):
    argument = "private-argument-in-a-test"
    backend = CodeAgentRevisionBackend(config_mapping={"command": [sys.executable, argument]})
    req = request(tmp_path)
    req.context_snapshot["old_log_path"] = str(tmp_path / "before-training.log")
    prepared = backend.prepare_revision(req)
    backend.write_session_meta(request=req, paths=prepared.paths, status="ready")
    workspace = prepared.paths.workspace_dir
    for path in workspace.rglob("*.json"):
        contents = path.read_text()
        assert str(tmp_path) not in contents, path.relative_to(workspace)
        assert argument not in contents, path.relative_to(workspace)


def test_openai_compatible_workspace_revision(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from shutil import which
    from threading import Thread

    calls = []
    key = "fixture-credential-for-local-server"
    check_in_sandbox = which("bwrap") is not None

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers["x-api-key"] == key and "Authorization" not in self.headers, payload))
            if len(calls) == 1:
                message = {"role": "assistant", "content": "Read the saved evidence"}
                reason = "stop"
            elif len(calls) == 2:
                tool_calls = []
                for index, (path, content) in enumerate([
                    ("output/revision_analysis.md", "Local analysis"),
                    ("output/revised_block.py", NOOP_BLOCK),
                ]):
                    tool_calls.append({
                        "id": str(index), "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": path, "content": content})},
                    })
                if check_in_sandbox:
                    tool_calls.append({"id": "check", "type": "function",
                                       "function": {"name": "self_check", "arguments": "{}"}})
                message = {"role": "assistant", "content": None, "tool_calls": tool_calls}
                reason = "tool_calls"
            else:
                message = {"role": "assistant", "content": "Done"}
                reason = "stop"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": message, "finish_reason": reason}]}).encode())

        def log_message(self, *args):
            pass

    for name in ("KNOWEVO_PROVIDER", "KNOWEVO_MODEL", "KNOWEVO_BASE_URL", "KNOWEVO_API_KEY",
                 "KNOWEVO_API_KEY_ENV", "KNOWEVO_API_KEY_HEADER"):
        monkeypatch.delenv(name, raising=False)
    netrc = tmp_path / "netrc"
    netrc.write_text("machine 127.0.0.1 login unrelated password unrelated\n")
    monkeypatch.setenv("NETRC", str(netrc))
    monkeypatch.setenv("TEST_VENDOR_KEY", key)
    monkeypatch.setattr("KnowEvo.agent.code_agent_revision.shutil.which", lambda binary: binary if binary == "bwrap" else None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        backend = CodeAgentRevisionBackend(config_mapping={
            "provider": "openai", "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "api_key_env": "TEST_VENDOR_KEY", "api_key_header": "x-api-key", "model": "test-vendor/test-model", "work_passes": 2,
        })
        prepared = backend.prepare_revision(request(tmp_path))
        result = asyncio.run(backend.revise(prepared))
    finally:
        server.shutdown()
        worker.join()
        server.server_close()
    assert result.status == "completed"
    assert result.revised_code.strip() == NOOP_BLOCK.strip()
    assert [v[:2] for v in calls] == [("/v1/chat/completions", True)] * 3
    assert calls[0][2]["model"] == "test-vendor/test-model"
    assert "self_check" not in [t["function"]["name"] for t in calls[0][2]["tools"]]
    assert "self_check" in [t["function"]["name"] for t in calls[1][2]["tools"]]
    assert (prepared.paths.scratch_dir / "pass-01.md").read_text() == "Read the saved evidence"
    messages = calls[2][2]["messages"]
    assert [m["role"] for m in messages[:5]] == ["system", "user", "assistant", "tool", "tool"]
    if check_in_sandbox:
        assert messages[-1]["tool_call_id"] == "check"
        status, result = messages[-1]["content"].split("\n", 1)
        assert status == "Exit code 0"
        assert json.loads(result)["ok"]
    assert (prepared.paths.workspace_dir / "output/revision_analysis.md").read_text() == "Local analysis"
    for path in prepared.paths.job_dir.rglob("*"):
        if path.is_file():
            assert key.encode() not in path.read_bytes()

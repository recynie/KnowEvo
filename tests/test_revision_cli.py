import json
from pathlib import Path
import shutil
import subprocess

import pytest

from KnowEvo.agent import revision_cli
from KnowEvo.agent.workspace_tools import workspace_python_command


def test_diagnostic_notes_reach_final_pass(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scratch").mkdir()
    config = {"model": "fixture", "work_passes": 2}
    Path("code_agent.json").write_text(json.dumps(config))
    for key in ("PROMPT", "SYSTEM_PROMPT"):
        path = tmp_path / key
        path.write_text(f"current {key}")
        monkeypatch.setenv(f"KNOWEVO_REVISION_{key}", str(path))
    monkeypatch.setenv("MINIMAX_API_KEY", "fixture")
    calls = []

    def local_pass(*, final, prompt, system_prompt, env, model):
        assert model == "fixture"
        assert "current PROMPT" in prompt
        if final:
            assert Path("scratch/pass-01.md").read_text() == "diagnosis"
            assert system_prompt == "current SYSTEM_PROMPT"
        calls.append(final)
        return {"result": "submitted" if final else "diagnosis", "num_turns": 2}

    monkeypatch.setattr(revision_cli, "run_pass", local_pass)
    revision_cli.main()
    assert calls == [False, True]
    assert [p["turns"] for p in json.loads(Path("scratch/agent_passes.json").read_text())] == [2, 2]


@pytest.mark.skipif(not shutil.which("bwrap"), reason="Bubblewrap is required for workspace execution")
def test_workspace_python_access(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    scratch = workspace / "scratch"
    scratch.mkdir(parents=True)
    sentinel = tmp_path / "outside"
    sentinel.write_text("private fixture")
    monkeypatch.setenv("MINIMAX_API_KEY", "fixture")
    (workspace / "probe.py").write_text(
        "import os, pathlib, sys\n"
        "assert 'MINIMAX_API_KEY' not in os.environ\n"
        "assert not pathlib.Path(sys.argv[1]).exists()\n"
        "try:\n"
        "    pathlib.Path('probe.py').write_text('overwrite')\n"
        "except OSError:\n"
        "    pathlib.Path('scratch/result').write_text('isolated')\n"
    )
    subprocess.run(workspace_python_command(workspace, "probe.py", [str(sentinel)]), check=True)
    assert (scratch / "result").read_text() == "isolated"


def test_provider_credential_and_model_selection(monkeypatch):
    from KnowEvo.agent.code_agent_revision import CodeAgentRevisionConfig
    from KnowEvo.agent.llm_provider import provider_connection

    for name in ("KNOWEVO_API_KEY", "KNOWEVO_BASE_URL", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "KNOWEVO_API_KEY_ENV", "KNOWEVO_API_KEY_HEADER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MINIMAX_API_KEY", "legacy")
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        provider_connection("anthropic")
    monkeypatch.setenv("KNOWEVO_API_KEY", "generic")
    monkeypatch.setenv("KNOWEVO_BASE_URL", "https://endpoint.invalid/")
    monkeypatch.setenv("KNOWEVO_PROVIDER", "anthropic")
    monkeypatch.setenv("KNOWEVO_MODEL", "my-model")
    cfg = CodeAgentRevisionConfig.from_mapping({"model": "original"})
    assert cfg.provider == "anthropic"
    assert cfg.model == "my-model"
    assert provider_connection(cfg.provider) == ("https://endpoint.invalid", "generic", "x-api-key")


def test_compatible_agent_file_boundaries(tmp_path, monkeypatch):
    from KnowEvo.agent.openai_revision import _write_file, read_file

    workspace = tmp_path / "job"
    (workspace / "scratch").mkdir(parents=True)
    monkeypatch.chdir(workspace)
    (workspace / "scratch" / "outside").symlink_to(tmp_path)
    with pytest.raises(ValueError):
        read_file("scratch/outside")
    with pytest.raises(ValueError):
        _write_file("scratch/outside/export", "content", final=True)
    with pytest.raises(ValueError):
        _write_file("output/revised_block.py", "content", final=False)
    with pytest.raises(ValueError):
        _write_file("src/runtime_contract.py", "content", final=True)
    _write_file("scratch/analysis.txt", "content", final=False)
    assert read_file("scratch/analysis.txt", offset=3) == "tent"


def test_custom_endpoint_key_does_not_cross_providers(monkeypatch):
    from KnowEvo.agent.code_agent_revision import CodeAgentRevisionConfig
    from KnowEvo.agent.llm_provider import provider_connection

    for name in ("KNOWEVO_API_KEY", "KNOWEVO_BASE_URL", "OPENAI_BASE_URL", "KNOWEVO_API_KEY_ENV"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "native")
    gateway = "https://gateway.invalid/v1"
    assert provider_connection("openai", gateway) == (gateway, "native", "Authorization")
    monkeypatch.setenv("KNOWEVO_API_KEY_ENV", "VENDOR_KEY")
    monkeypatch.setenv("VENDOR_KEY", "vendor")
    assert provider_connection("openai", gateway) == (gateway, "vendor", "Authorization")
    monkeypatch.setenv("KNOWEVO_PROVIDER", "openai")
    monkeypatch.setenv("KNOWEVO_MODEL", "test-model")
    cfg = CodeAgentRevisionConfig.from_mapping({
        "provider": "minimax", "model": "legacy", "base_url": "https://legacy.invalid",
        "api_key_env": "MINIMAX_API_KEY",
    })
    assert (cfg.provider, cfg.model, cfg.base_url, cfg.api_key_env) == ("openai", "test-model", "", "")

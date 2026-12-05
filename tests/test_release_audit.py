from pathlib import Path
import re

from KnowEvo.agent.code_agent_revision import CodeAgentRevisionBackend
from KnowEvo.tasks.registry import get_task_pack_definition


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}


def test_release_sources_and_configuration():
    credentials = re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
        r"\b(?:AKIA[A-Z0-9]{16}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{32,})\b"
    )
    personal_path = re.compile(r"(?<![\w/])/(?:home|Users)/[\w.-]+/")
    for path in ROOT.rglob("*"):
        parts = path.relative_to(ROOT).parts
        if EXCLUDED.intersection(parts) or parts[0] == "runs" or not path.is_file():
            continue
        assert path.name != ".env"
        if path.suffix in {".py", ".toml", ".md", ".txt"}:
            contents = path.read_text(encoding="utf-8")
            assert not credentials.search(contents), parts
            assert not personal_path.search(contents), parts


def test_release_entry_points():
    assert callable(CodeAgentRevisionBackend.prepare_revision)
    assert (ROOT / "train.py").is_file()
    for task in ("stability", "solubility"):
        assert len(get_task_pack_definition(task).default_block_sources) == 5

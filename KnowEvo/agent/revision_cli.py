"""Run diagnostic and final revision passes with the configured service."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from KnowEvo.agent.llm_provider import provider_connection
from KnowEvo.agent.openai_revision import run_openai_pass


def run_pass(
    *, prompt: str, system_prompt: str, model: str, final: bool, env: dict[str, str],
) -> dict:
    tools = ["Read", "Glob", "Grep", "Write", "Edit"]
    permissions = ["Read", "Glob", "Grep", "Write(./scratch/**)", "Edit(./scratch/**)"]
    workspace_tools = ["query_evidence", "run_scratch"]
    if final:
        workspace_tools.append("self_check")
        for name in ("revision_analysis.md", "revised_block.py"):
            permissions.extend([f"Write(./output/{name})", f"Edit(./output/{name})"])
    permissions.extend(f"mcp__knowevo__{name}" for name in workspace_tools)
    stage_limits = [] if final else ["--disallowedTools", "mcp__knowevo__self_check"]

    server = {"command": sys.executable, "args": [str(Path(__file__).with_name("workspace_tools.py"))]}
    result = subprocess.run(
        [
            "claude", "--print", "--bare", "--restricted", "--strict-mcp-config",
            "--mcp-config", json.dumps({"mcpServers": {"knowevo": server}}),
            "--no-session-persistence", "--model", model, "--output-format", "json",
            "--permission-mode", "dontAsk", "--tools", ",".join(tools),
            "--allowedTools", *permissions, *stage_limits, "--system-prompt", system_prompt,
        ],
        input=prompt, env=env, capture_output=True, text=True,
    )
    if result.returncode:
        detail = result.stderr.strip() or "Claude Code failed. Check the model and provider credentials."
    else:
        response = json.loads(result.stdout)
        if not response.get("is_error"):
            return response
        detail = response.get("result") or "Claude Code returned an error."
    key = env.get("ANTHROPIC_API_KEY") or env.get("ANTHROPIC_AUTH_TOKEN")
    raise RuntimeError(detail.replace(key, "[redacted]") if key else detail)


def write_pass_record(path: Path, content: str) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def main() -> None:
    config = json.loads(Path("code_agent.json").read_text(encoding="utf-8"))
    prompt = Path(os.environ["KNOWEVO_REVISION_PROMPT"]).read_text(encoding="utf-8")
    system_prompt = Path(os.environ["KNOWEVO_REVISION_SYSTEM_PROMPT"]).read_text(encoding="utf-8")
    scratch = Path("scratch")
    passes = config["work_passes"]
    stats = []
    provider = config.get("provider", "minimax")
    endpoint, key, header = provider_connection(provider)
    with tempfile.TemporaryDirectory(prefix="knowevo-cli-") as config_dir:
        env = {
            "PATH": os.environ["PATH"],
            "HOME": config_dir,
            "CLAUDE_CONFIG_DIR": config_dir,
            "ANTHROPIC_BASE_URL": endpoint,
            ("ANTHROPIC_AUTH_TOKEN" if header.lower() == "authorization" else "ANTHROPIC_API_KEY"): key,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "ENABLE_TOOL_SEARCH": "false",
        }
        for index in range(1, passes + 1):
            final = index == passes
            if final:
                instructions = (
                    "Read prior scratch/pass-*.md notes if present. "
                    "Use the self_check workspace tool to validate your output.\n" + prompt
                )
                policy = system_prompt
            else:
                instructions = (
                    f"Diagnostic pass {index} of {passes}. Read TASK.md, the current evidence and prior notes. "
                    "Use scratch files for analysis. Return a diagnostic note for the next pass.\n"
                    f"The final pass has this assignment:\n{prompt}"
                )
                policy = "Inspect the workspace and prepare diagnostic notes. Only the final pass submits artifacts."
            pass_args = dict(prompt=instructions, system_prompt=policy, model=config["model"], final=final)
            if provider == "openai":
                response = run_openai_pass(**pass_args, endpoint=endpoint, key=key, header=header)
            else:
                response = run_pass(**pass_args, env=env)
            note = response.get("result") or ""
            if not final:
                if not note.strip():
                    raise ValueError(f"Diagnostic pass {index} returned no note")
                write_pass_record(scratch / f"pass-{index:02}.md", note)
            stats.append({
                "pass": index, "stage": "final" if final else "diagnostic", "turns": response.get("num_turns"),
            })
            write_pass_record(scratch / "agent_passes.json", json.dumps(stats, indent=2))
        print(note)


if __name__ == "__main__":
    main()

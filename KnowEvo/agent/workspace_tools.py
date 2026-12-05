"""Run revision workspace tools in a private Linux namespace."""

from __future__ import annotations

import subprocess
import sys
import sysconfig
from pathlib import Path


def workspace_python_command(workspace: Path, script: str, args: list[str]) -> list[str]:
    workspace = workspace.resolve()
    runtime = Path(sys.base_prefix).resolve()
    python = Path(sys.executable).resolve().relative_to(runtime)
    package_root = Path(__file__).resolve().parents[1]
    command = [
        "bwrap", "--die-with-parent", "--new-session", "--unshare-all", "--clearenv",
        "--ro-bind", "/usr", "/usr",
    ]
    for lib in ("/lib", "/lib64"):
        if Path(lib).exists():
            command.extend(["--ro-bind", lib, lib])
    return command + [
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--ro-bind", str(runtime), "/runtime",
        "--ro-bind", sysconfig.get_path("purelib"), "/packages",
        "--ro-bind", str(package_root), "/app/KnowEvo",
        "--ro-bind", str(workspace), "/workspace",
        "--bind", str(workspace / "scratch"), "/workspace/scratch",
        "--chdir", "/workspace",
        "--setenv", "PATH", "/runtime/bin:/usr/bin",
        "--setenv", "PYTHONPATH", "/app:/packages",
        "--setenv", "HOME", "/tmp",
        str(Path("/runtime") / python), "-B", script, *args,
    ]


def run_script(script: str, *args: str) -> str:
    result = subprocess.run(
        workspace_python_command(Path.cwd(), script, list(args)),
        capture_output=True, text=True, timeout=90,
    )
    return f"Exit code {result.returncode}\n{result.stdout}{result.stderr}"


def query_evidence(case: str = "", field: str = "") -> str:
    """List recorded cases or retrieve a case and an optional dotted field."""
    args = []
    if case:
        args.extend(["--case", case])
    if field:
        args.extend(["--field", field])
    return run_script("tools/evidence_query.py", *args)


def run_scratch(script: str) -> str:
    """Execute a Python analysis file from the scratch directory."""
    scratch = (Path.cwd() / "scratch").resolve()
    path = (scratch / script).resolve()
    if not path.is_relative_to(scratch) or path.suffix != ".py":
        raise ValueError("Choose a Python file in scratch/")
    return run_script(str(Path("scratch") / path.relative_to(scratch)))


def self_check() -> str:
    """Run the workspace contract checks on the final candidate."""
    return run_script("src/self_check_revision.py")


def serve() -> None:
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("knowevo")
    for tool in (query_evidence, run_scratch, self_check):
        server.tool()(tool)
    server.run()


if __name__ == "__main__":
    serve()

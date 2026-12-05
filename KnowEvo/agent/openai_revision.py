"""Run a revision pass using an OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import requests

from .workspace_tools import query_evidence, run_scratch, self_check

READ_LIMIT = 24000
OUTPUTS = {"output/revised_block.py", "output/revision_analysis.md"}


def _workspace_path(path: str) -> Path:
    root = Path.cwd().resolve()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Use a path inside the current workspace")
    return resolved


def list_files(path: str = ".") -> str:
    """List the files and subdirectories at a workspace path."""
    return "\n".join(sorted(p.name + ("/" if p.is_dir() else "") for p in _workspace_path(path).iterdir()))


def read_file(path: str, offset: int = 0) -> str:
    """Read a workspace text file, starting at an optional character offset."""
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    with _workspace_path(path).open(encoding="utf-8") as stream:
        while offset and (chunk := stream.read(min(offset, READ_LIMIT))):
            offset -= len(chunk)
        return stream.read(READ_LIMIT)


def _write_file(path: str, content: str, *, final: bool) -> str:
    target = _workspace_path(path)
    relative = target.relative_to(Path.cwd())
    if not (relative.parts[:1] == ("scratch",) or (final and relative.as_posix() in OUTPUTS)):
        raise ValueError("Write scratch files or the two requested final outputs")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return "Written"


def _tool(function, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": function.__name__,
            "description": function.__doc__.strip(),
            "parameters": {
                "type": "object", "properties": properties, "required": list(required),
                "additionalProperties": False,
            },
        },
    }


def run_openai_pass(*, prompt, system_prompt, model, final, endpoint, key, header):
    def write_file(path: str, content: str):
        """Write a text file in scratch/ or, on the final pass, one of the two requested outputs."""
        return _write_file(path, content, final=final)

    def authenticate(request):
        request.headers[header] = "Bearer " + key if header.lower() == "authorization" else key
        return request

    string = {"type": "string"}
    specs = [
        (list_files, {"path": string}, []),
        (read_file, {"path": string, "offset": {"type": "integer", "minimum": 0}}, ["path"]),
        (write_file, {"path": string, "content": string}, ["path", "content"]),
        (query_evidence, {"case": string, "field": string}, []),
        (run_scratch, {"script": string}, ["script"]),
    ]
    if final:
        specs.append((self_check, {}, []))
    tools = [_tool(fn, props, required) for fn, props, required in specs]
    functions = {fn.__name__: fn for fn, _, _ in specs}
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
    turns = 0
    with requests.Session() as session:
        session.auth = authenticate
        while True:
            turns += 1
            try:
                response = session.post(
                    endpoint + "/chat/completions",
                    json={"model": model, "messages": messages, "tools": tools},
                    timeout=(15, 900), allow_redirects=False,
                )
            except requests.RequestException as exc:
                raise RuntimeError(f"Chat completions request failed ({type(exc).__name__})") from None
            if response.status_code != 200:
                raise RuntimeError(f"Chat completions returned HTTP {response.status_code} for model {model}")
            choice = response.json()["choices"][0]
            message = choice["message"]
            calls = message.get("tool_calls") or []
            if not calls:
                if choice.get("finish_reason") not in (None, "stop"):
                    raise RuntimeError(f"Revision stopped with finish_reason={choice['finish_reason']}")
                return {"result": message.get("content") or "", "num_turns": turns}
            turn = {"role": "assistant", "content": message.get("content"), "tool_calls": calls}
            if "reasoning_content" in message:
                turn["reasoning_content"] = message["reasoning_content"]
            messages.append(turn)
            for call in calls:
                try:
                    function = functions[call["function"]["name"]]
                    args = json.loads(call["function"]["arguments"])
                    result = function(**args)
                except (KeyError, TypeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
                    result = f"Tool error: {exc}"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result[:READ_LIMIT]})

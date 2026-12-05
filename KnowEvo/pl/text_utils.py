from __future__ import annotations

import re

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

console = Console()


def print_md(*values: str, title: str = "", sep: str = " ", end: str = "\n") -> None:
    try:
        console.print(
            *[Panel(Markdown(str(value)), title=title) for value in values],
            sep=sep,
            end=end,
        )
    except ValueError:
        pass


def extract_last_code_block(text: str) -> str | None:
    end_pos = text.rfind("```")
    if end_pos == -1:
        return None
    start_pos = text.rfind("```", 0, end_pos)
    if start_pos == -1:
        return None
    code_content = text[start_pos + 3 : end_pos]
    newline_pos = code_content.find("\n")
    if newline_pos != -1:
        language_hint = code_content[:newline_pos].strip()
        if language_hint and re.fullmatch(r"[A-Za-z0-9_.+-]+", language_hint):
            code_content = code_content[newline_pos + 1 :]
    return code_content[1:] if code_content.startswith("\n") else code_content

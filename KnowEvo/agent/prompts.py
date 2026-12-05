from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@lru_cache(maxsize=None)
def load_prompt_text(filename: str) -> str:
    path = PROMPTS_DIR / filename
    return path.read_text(encoding="utf-8").strip()


CODE_AGENT_REVISION_SYSTEM_PROMPT = load_prompt_text("code_agent_revision_system_prompt.md")
KNOWEVO_BLOCK_REVISION_SKILL = load_prompt_text("KnowEvo_block_revision_skill.md")

SKILL_REGISTRY: dict[str, str] = {
    "KnowEvo-block-revision": KNOWEVO_BLOCK_REVISION_SKILL,
}


__all__ = [
    "CODE_AGENT_REVISION_SYSTEM_PROMPT",
    "KNOWEVO_BLOCK_REVISION_SKILL",
    "PROMPTS_DIR",
    "SKILL_REGISTRY",
    "load_prompt_text",
]

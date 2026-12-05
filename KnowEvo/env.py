from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_KnowEvo_dotenv(*, override: bool = False) -> bool:
    """Load the repository .env file from a stable path.

    KNOWEVO_DOTENV_PATH exists for tests and ad-hoc runs that need a different
    env file without changing the working directory.
    """

    raw_path = os.getenv("KNOWEVO_DOTENV_PATH")
    dotenv_path = Path(raw_path).expanduser() if raw_path else _repo_root() / ".env"
    return load_dotenv(dotenv_path=dotenv_path, override=override)

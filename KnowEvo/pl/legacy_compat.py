from __future__ import annotations

"""Shared one-shot warnings for bounded legacy compatibility reads."""

import logging


logger = logging.getLogger(__name__)
_WARNED_LEGACY_READS: set[tuple[str, str]] = set()


def warn_legacy_field_read(
    *,
    context: str,
    field_name: str,
    replacement: str | None = None,
) -> None:
    key = (context, field_name)
    if key in _WARNED_LEGACY_READS:
        return
    _WARNED_LEGACY_READS.add(key)
    replacement_note = f" Use `{replacement}` instead." if replacement else ""
    logger.warning(
        "Legacy compatibility read in %s consumed `%s` from a generic framework path.%s",
        context,
        field_name,
        replacement_note,
    )

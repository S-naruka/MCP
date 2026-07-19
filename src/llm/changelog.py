"""Bounded one-sentence changelog generation."""

from __future__ import annotations

import sqlite3
from typing import Any

from .local import generate as local_generate


def _change_name(change: Any) -> str:
    if isinstance(change, dict):
        return str(change.get("name") or change.get("symbol_name") or change.get("new_name") or "unnamed")
    return str(change)


def _centrality(change: Any) -> float:
    return float(change.get("centrality_score", 0)) if isinstance(change, dict) else 0.0


def generate_changelog_note(
    conn: sqlite3.Connection,
    added: list[Any],
    removed: list[Any],
    renamed: list[Any],
    modified: list[Any],
    model: str,
    host: str,
) -> str:
    """Generate one changelog sentence from at most ten highest-impact changes."""
    del conn  # The caller supplies changes already annotated with centrality.
    changes = [
        (kind, change)
        for kind, group in (("added", added), ("removed", removed), ("renamed", renamed), ("modified", modified))
        for change in group
    ]
    changes.sort(key=lambda item: _centrality(item[1]), reverse=True)
    shown, remaining = changes[:10], len(changes) - 10
    details = "\n".join(f"- {kind}: {_change_name(change)}" for kind, change in shown) or "- no symbol changes"
    if remaining > 0:
        details += f"\n- ... and {remaining} more changes"
    prompt = (
        "Write exactly one concise release-note sentence from these code changes. "
        "Do not invent details.\n\nChanges:\n" + details
    )
    return local_generate(prompt, model, host)

"""Persistence helpers for indexed Git versions and per-symbol changes."""

from __future__ import annotations

import sqlite3
from typing import Any


def record_version(
    conn: sqlite3.Connection, commit_hash: str, timestamp: str, changelog_note: str | None = None,
    *, commit: bool = True,
) -> int:
    """Insert a version snapshot and return its database id."""
    cursor = conn.execute(
        "INSERT INTO versions (commit_hash, timestamp, changelog_note) VALUES (?, ?, ?)",
        (commit_hash, timestamp, changelog_note),
    )
    if commit:
        conn.commit()
    return int(cursor.lastrowid)


def record_diff(
    conn: sqlite3.Connection,
    version_id: int,
    symbol_id: int | None,
    change_type: str,
    detail: str | None = None,
    *, commit: bool = True,
) -> None:
    """Record one added, removed, renamed, or modified symbol change."""
    conn.execute(
        "INSERT INTO version_diffs (version_id, symbol_id, change_type, detail) VALUES (?, ?, ?, ?)",
        (version_id, symbol_id, change_type, detail),
    )
    if commit:
        conn.commit()


def get_last_version(conn: sqlite3.Connection) -> dict[str, Any] | None:
    """Return the newest recorded version, if any."""
    row = conn.execute("SELECT * FROM versions ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None

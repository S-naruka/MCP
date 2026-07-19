"""MCP handler for symbol change history, including rename lineage."""

from __future__ import annotations

import sqlite3
from typing import Any


def _lineage_ids(conn: sqlite3.Connection, symbol_id: int) -> set[int]:
    ids, pending = {symbol_id}, [symbol_id]
    while pending:
        current = pending.pop()
        rows = conn.execute(
            "SELECT id, renamed_from_id FROM symbols WHERE id = ? OR renamed_from_id = ?",
            (current, current),
        ).fetchall()
        for row in rows:
            for candidate in (row["id"], row["renamed_from_id"]):
                if candidate is not None and candidate not in ids:
                    ids.add(candidate)
                    pending.append(candidate)
    return ids


async def get_version_history(conn: sqlite3.Connection, symbol_name: str) -> dict[str, Any]:
    """Return persisted diff history for a symbol and its rename ancestors/descendants."""
    symbol = conn.execute("SELECT * FROM symbols WHERE name = ? ORDER BY id DESC LIMIT 1", (symbol_name,)).fetchone()
    if symbol is None:
        raise ValueError(f"Symbol is not indexed: {symbol_name}")
    ids = _lineage_ids(conn, int(symbol["id"]))
    placeholders = ", ".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT version_diffs.version_id, versions.commit_hash, versions.timestamp, "
        f"version_diffs.change_type, versions.changelog_note FROM version_diffs "
        f"JOIN versions ON versions.id = version_diffs.version_id "
        f"WHERE version_diffs.symbol_id IN ({placeholders}) ORDER BY version_diffs.version_id, version_diffs.id",
        tuple(ids),
    ).fetchall()
    return {"symbol_name": symbol_name, "history": [dict(row) for row in rows]}

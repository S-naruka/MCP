"""Version-change processing: additions, tombstones, and exact-hash renames."""

from __future__ import annotations

import sqlite3
from typing import Any

from .version_store import record_diff


def _field(symbol: Any, field: str, default: Any = None) -> Any:
    return symbol.get(field, default) if isinstance(symbol, dict) else getattr(symbol, field, default)


def _as_dict(symbol: Any) -> dict[str, Any]:
    if isinstance(symbol, dict):
        return dict(symbol)
    return {
        field: _field(symbol, field)
        for field in ("id", "file_id", "name", "content_hash", "centrality_score")
    }


def _symbol_id(conn: sqlite3.Connection, symbol: dict[str, Any]) -> int | None:
    if symbol.get("id") is not None:
        return int(symbol["id"])
    if symbol.get("file_id") is None:
        return None
    row = conn.execute(
        "SELECT id FROM symbols WHERE file_id = ? AND name = ? AND status = 'active' "
        "ORDER BY id DESC LIMIT 1",
        (symbol["file_id"], symbol["name"]),
    ).fetchone()
    return int(row["id"]) if row else None


def process_version_changes(
    conn: sqlite3.Connection,
    old_symbols: list[dict[str, Any]],
    new_symbols: list[dict[str, Any]],
    version_id: int,
    conn_llm_args: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Compare persisted symbol snapshots and retain removal/rename history.

    ``new_symbols`` should be the freshly upserted rows. Parsed-symbol objects
    without database ids may still be classified, but cannot be linked to edges or
    version-diff rows until they have been persisted.
    """
    del conn_llm_args  # Changelog generation is deliberately orchestrated by the CLI.
    old = [_as_dict(symbol) for symbol in old_symbols]
    new = [_as_dict(symbol) for symbol in new_symbols]
    old_by_name = {symbol["name"]: symbol for symbol in old}
    new_by_name = {symbol["name"]: symbol for symbol in new}

    added = [symbol for name, symbol in new_by_name.items() if name not in old_by_name]
    removed_candidates = [symbol for name, symbol in old_by_name.items() if name not in new_by_name]
    modified = [
        new_by_name[name] for name in old_by_name.keys() & new_by_name.keys()
        if old_by_name[name].get("content_hash") != new_by_name[name].get("content_hash")
    ]
    renamed: list[dict[str, Any]] = []
    remaining_added = list(added)
    remaining_removed = []

    for old_symbol in removed_candidates:
        match = next(
            (candidate for candidate in remaining_added
             if candidate.get("content_hash") == old_symbol.get("content_hash")),
            None,
        )
        if match is None:
            remaining_removed.append(old_symbol)
            continue
        remaining_added.remove(match)
        old_id, new_id = _symbol_id(conn, old_symbol), _symbol_id(conn, match)
        if old_id is not None and new_id is not None:
            conn.execute("UPDATE symbols SET renamed_from_id = ? WHERE id = ?", (old_id, new_id))
            conn.execute("UPDATE edges SET source_id = ? WHERE source_id = ?", (new_id, old_id))
            conn.execute("UPDATE edges SET target_id = ? WHERE target_id = ?", (new_id, old_id))
            conn.execute("UPDATE symbols SET status = 'removed' WHERE id = ?", (old_id,))
            record_diff(conn, version_id, new_id, "renamed", f"renamed from {old_symbol['name']}")
        renamed.append({**match, "renamed_from": old_symbol})

    for symbol in remaining_removed:
        symbol_id = _symbol_id(conn, symbol)
        if symbol_id is not None:
            conn.execute("UPDATE symbols SET status = 'removed' WHERE id = ?", (symbol_id,))
            conn.execute(
                "UPDATE edges SET is_historical = 1 WHERE source_id = ? OR target_id = ?",
                (symbol_id, symbol_id),
            )
            record_diff(conn, version_id, symbol_id, "removed")

    for symbol in remaining_added:
        symbol_id = _symbol_id(conn, symbol)
        if symbol_id is not None:
            record_diff(conn, version_id, symbol_id, "added")

    for symbol in modified:
        symbol_id = _symbol_id(conn, symbol)
        if symbol_id is not None:
            conn.execute("UPDATE symbols SET has_summary = 0 WHERE id = ?", (symbol_id,))
            record_diff(conn, version_id, symbol_id, "modified")

    conn.commit()
    return {"added": remaining_added, "removed": remaining_removed, "renamed": renamed, "modified": modified}

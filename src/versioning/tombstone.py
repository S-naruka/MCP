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
        for field in ("id", "file_id", "name", "type", "parent_id", "content_hash", "centrality_score")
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


def _drop_vector(conn: sqlite3.Connection, symbol_id: int) -> None:
    table_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'vec_symbols'"
    ).fetchone()
    if table_exists:
        conn.execute("DELETE FROM vec_symbols WHERE symbol_id = ?", (symbol_id,))


def process_version_changes(
    conn: sqlite3.Connection,
    old_symbols: list[dict[str, Any]],
    new_symbols: list[dict[str, Any]],
    version_id: int,
    conn_llm_args: dict[str, Any],
    *,
    commit: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Compare symbol snapshots, retaining removals and exact-hash rename lineage."""
    del conn_llm_args
    old = [_as_dict(symbol) for symbol in old_symbols]
    new = [_as_dict(symbol) for symbol in new_symbols]

    old_by_id = {int(symbol["id"]): symbol for symbol in old if symbol.get("id") is not None}
    new_by_id = {int(symbol["id"]): symbol for symbol in new if symbol.get("id") is not None}
    stable_ids = old_by_id.keys() & new_by_id.keys()
    modified = [
        new_by_id[symbol_id] for symbol_id in stable_ids
        if old_by_id[symbol_id].get("content_hash") != new_by_id[symbol_id].get("content_hash")
    ]

    unmatched_old = [symbol for symbol in old if symbol.get("id") is None or int(symbol["id"]) not in stable_ids]
    unmatched_new = [symbol for symbol in new if symbol.get("id") is None or int(symbol["id"]) not in stable_ids]

    # Support id-less callers without collapsing common names such as methods named __init__.
    for old_symbol in list(unmatched_old):
        identity = (old_symbol.get("file_id"), old_symbol.get("name"), old_symbol.get("type"), old_symbol.get("parent_id"))
        match = next((candidate for candidate in unmatched_new if (
            candidate.get("file_id"), candidate.get("name"), candidate.get("type"), candidate.get("parent_id")
        ) == identity), None)
        if match is None:
            continue
        unmatched_old.remove(old_symbol)
        unmatched_new.remove(match)
        if old_symbol.get("content_hash") != match.get("content_hash"):
            modified.append(match)

    renamed: list[dict[str, Any]] = []
    for old_symbol in list(unmatched_old):
        match = next(
            (candidate for candidate in unmatched_new
             if candidate.get("content_hash") == old_symbol.get("content_hash")),
            None,
        )
        if match is None:
            continue
        unmatched_old.remove(old_symbol)
        unmatched_new.remove(match)
        old_id, new_id = _symbol_id(conn, old_symbol), _symbol_id(conn, match)
        if old_id is not None and new_id is not None:
            conn.execute("UPDATE symbols SET renamed_from_id = ? WHERE id = ?", (old_id, new_id))
            conn.execute("UPDATE edges SET source_id = ? WHERE source_id = ?", (new_id, old_id))
            conn.execute("UPDATE edges SET target_id = ? WHERE target_id = ?", (new_id, old_id))
            conn.execute("UPDATE symbols SET status = 'removed' WHERE id = ?", (old_id,))
            _drop_vector(conn, old_id)
            record_diff(conn, version_id, new_id, "renamed", f"renamed from {old_symbol['name']}", commit=False)
        renamed.append({**match, "renamed_from": old_symbol})

    for symbol in unmatched_old:
        symbol_id = _symbol_id(conn, symbol)
        if symbol_id is not None:
            conn.execute("UPDATE symbols SET status = 'removed' WHERE id = ?", (symbol_id,))
            conn.execute(
                "UPDATE edges SET is_historical = 1 WHERE source_id = ? OR target_id = ?",
                (symbol_id, symbol_id),
            )
            _drop_vector(conn, symbol_id)
            record_diff(conn, version_id, symbol_id, "removed", commit=False)

    for symbol in unmatched_new:
        symbol_id = _symbol_id(conn, symbol)
        if symbol_id is not None:
            record_diff(conn, version_id, symbol_id, "added", commit=False)

    for symbol in modified:
        symbol_id = _symbol_id(conn, symbol)
        if symbol_id is not None:
            conn.execute("UPDATE symbols SET has_summary = 0 WHERE id = ?", (symbol_id,))
            record_diff(conn, version_id, symbol_id, "modified", commit=False)

    if commit:
        conn.commit()
    return {
        "added": unmatched_new,
        "removed": unmatched_old,
        "renamed": renamed,
        "modified": modified,
    }

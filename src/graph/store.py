"""SQLite read/write helpers for the codebase graph."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from typing import Any

from .schema import set_meta, utc_now


def _value(symbol: Any, name: str, default: Any = None) -> Any:
    """Read a field from either a ParsedSymbol dataclass or mapping."""
    if isinstance(symbol, dict):
        return symbol.get(name, default)
    return getattr(symbol, name, default)


def _row_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def upsert_file(
    conn: sqlite3.Connection, file_path: str, content_hash: str, *, commit: bool = True
) -> int:
    """Create or update a file while preserving its stable database id."""
    row = conn.execute("SELECT id FROM files WHERE file_path = ?", (file_path,)).fetchone()
    if row:
        conn.execute(
            "UPDATE files SET content_hash = ?, last_updated = ? WHERE id = ?",
            (content_hash, utc_now(), row["id"]),
        )
        file_id = row["id"]
    else:
        cursor = conn.execute(
            "INSERT INTO files (file_path, content_hash, last_updated) VALUES (?, ?, ?)",
            (file_path, content_hash, utc_now()),
        )
        file_id = cursor.lastrowid
    if commit:
        conn.commit()
    return int(file_id)


def upsert_symbol(
    conn: sqlite3.Connection, file_id: int, parsed_symbol: Any, parent_id: int | None = None,
    *, commit: bool = True,
) -> int:
    """Create or update a parsed symbol while preserving its id and summary state."""
    name, symbol_type = _value(parsed_symbol, "name"), _value(parsed_symbol, "type")
    if parent_id is None:
        row = conn.execute(
            "SELECT id FROM symbols WHERE file_id = ? AND name = ? AND type = ? "
            "AND parent_id IS NULL ORDER BY id LIMIT 1",
            (file_id, name, symbol_type),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id FROM symbols WHERE file_id = ? AND name = ? AND type = ? "
            "AND parent_id = ? ORDER BY id LIMIT 1",
            (file_id, name, symbol_type, parent_id),
        ).fetchone()

    fields = (
        _value(parsed_symbol, "start_line"),
        _value(parsed_symbol, "end_line"),
        _value(parsed_symbol, "signature"),
        _value(parsed_symbol, "raw_docstring"),
        _value(parsed_symbol, "content_hash"),
        parent_id,
    )
    if row:
        conn.execute(
            "UPDATE symbols SET start_line = ?, end_line = ?, signature = ?, "
            "raw_docstring = ?, content_hash = ?, parent_id = ?, status = 'active' WHERE id = ?",
            (*fields, row["id"]),
        )
        symbol_id = row["id"]
    else:
        cursor = conn.execute(
            "INSERT INTO symbols (file_id, name, type, start_line, end_line, signature, "
            "raw_docstring, content_hash, parent_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (file_id, name, symbol_type, *fields),
        )
        symbol_id = cursor.lastrowid
    if commit:
        conn.commit()
    return int(symbol_id)


def insert_edge(
    conn: sqlite3.Connection, source_id: int, target_id: int, edge_type: str, *, commit: bool = True
) -> None:
    """Insert a non-historical graph edge once; schema lacks a uniqueness constraint."""
    exists = conn.execute(
        "SELECT 1 FROM edges WHERE source_id = ? AND target_id = ? "
        "AND edge_type = ? AND is_historical = 0 LIMIT 1",
        (source_id, target_id, edge_type),
    ).fetchone()
    if not exists:
        conn.execute(
            "INSERT INTO edges (source_id, target_id, edge_type) VALUES (?, ?, ?)",
            (source_id, target_id, edge_type),
        )
        if commit:
            conn.commit()


def resolve_call_edges(
    conn: sqlite3.Connection, file_id: int, parsed_symbols: Iterable[Any], *, commit: bool = True
) -> None:
    """Resolve unambiguous same-file raw call names into ``calls`` edges.

    Imports are intentionally not resolved: Phase 1 does not persist the imported
    member names, and this heuristic must skip rather than guess cross-file targets.
    """
    db_symbols = conn.execute(
        "SELECT id, name, type, parent_id FROM symbols WHERE file_id = ? AND status = 'active'",
        (file_id,),
    ).fetchall()
    targets_by_name: dict[str, list[sqlite3.Row]] = {}
    for row in db_symbols:
        targets_by_name.setdefault(row["name"], []).append(row)

    for parsed in parsed_symbols:
        source_candidates = [
            row for row in db_symbols
            if row["name"] == _value(parsed, "name") and row["type"] == _value(parsed, "type")
        ]
        if len(source_candidates) != 1:
            # Same-named methods in separate classes cannot be safely identified
            # without the caller supplying parent ids; skip rather than guess.
            continue
        source_id = source_candidates[0]["id"]
        for called_name in set(_value(parsed, "called_names", [])):
            candidates = targets_by_name.get(called_name, [])
            if len(candidates) == 1:
                insert_edge(conn, source_id, candidates[0]["id"], "calls", commit=False)
    if commit:
        conn.commit()


def retire_call_edges(conn: sqlite3.Connection, symbol_ids: Iterable[int], *, commit: bool = True) -> None:
    """Retire live outgoing call edges before recomputing changed symbols."""
    ids = tuple(set(symbol_ids))
    if ids:
        placeholders = ", ".join("?" for _ in ids)
        conn.execute(
            f"UPDATE edges SET is_historical = 1 WHERE edge_type = 'calls' "
            f"AND is_historical = 0 AND source_id IN ({placeholders})",
            ids,
        )
    if commit:
        conn.commit()


def get_symbol_by_name(conn: sqlite3.Connection, name: str) -> dict[str, Any] | None:
    """Return the first active symbol with this name, or ``None``."""
    row = conn.execute(
        "SELECT symbols.*, files.file_path FROM symbols JOIN files ON files.id = symbols.file_id "
        "WHERE symbols.name = ? AND symbols.status = 'active' ORDER BY symbols.id LIMIT 1",
        (name,),
    ).fetchone()
    return _row_dict(row)


def get_symbols_for_file(conn: sqlite3.Connection, file_id: int) -> list[dict[str, Any]]:
    """Return active symbols in source order for a file."""
    rows = conn.execute(
        "SELECT * FROM symbols WHERE file_id = ? AND status = 'active' ORDER BY start_line, id",
        (file_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def get_file_by_path(conn: sqlite3.Connection, file_path: str) -> dict[str, Any] | None:
    """Return a file row by its indexed path."""
    return _row_dict(conn.execute("SELECT * FROM files WHERE file_path = ?", (file_path,)).fetchone())


def mark_bm25_dirty(conn: sqlite3.Connection, *, commit: bool = True) -> None:
    """Signal that the lazy in-memory BM25 index must be rebuilt."""
    set_meta(conn, "bm25_dirty", "1", commit=commit)

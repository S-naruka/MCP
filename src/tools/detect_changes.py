"""MCP handler for reporting persisted version changes."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from src.graph.centrality import recompute_centrality
from src.graph.schema import utc_now
from src.graph.store import get_file_by_path, mark_bm25_dirty, resolve_call_edges, upsert_file, upsert_symbol
from src.parser.ast_parser import parse_file
from src.versioning.git_diff import get_changed_files, get_current_commit, is_git_repo
from src.versioning.tombstone import process_version_changes
from src.versioning.version_store import get_last_version, record_version


def _file_row(conn: sqlite3.Connection, repo_path: str, changed_path: str) -> dict[str, Any] | None:
    for candidate in (changed_path, str(Path(repo_path) / changed_path), str((Path(repo_path) / changed_path).resolve())):
        row = get_file_by_path(conn, candidate)
        if row:
            return row
    return None


def _upsert_parsed_symbols(conn: sqlite3.Connection, file_id: int, parsed_symbols: list[Any]) -> list[dict[str, Any]]:
    """Persist parser output in parent-first order and return its database rows."""
    class_ids: dict[str, int] = {}
    ids: list[int] = []
    for symbol in parsed_symbols:
        symbol_id = upsert_symbol(conn, file_id, symbol, class_ids.get(symbol.parent_name))
        ids.append(symbol_id)
        if symbol.type == "class":
            class_ids[symbol.name] = symbol_id
    resolve_call_edges(conn, file_id, parsed_symbols)
    if not ids:
        return []
    placeholders = ", ".join("?" for _ in ids)
    return [dict(row) for row in conn.execute(
        f"SELECT * FROM symbols WHERE id IN ({placeholders})", tuple(ids)
    ).fetchall()]


async def detect_changes(
    conn: sqlite3.Connection, repo_path: str, since_version: str = "last"
) -> dict[str, Any]:
    """Diff Git changes, update changed Python files, and return the recorded changes."""
    if since_version == "last":
        from_version = get_last_version(conn)
    else:
        row = conn.execute(
            "SELECT * FROM versions WHERE commit_hash = ? OR id = ? ORDER BY id DESC LIMIT 1",
            (since_version, since_version if since_version.isdigit() else -1),
        ).fetchone()
        from_version = dict(row) if row else None
    if not is_git_repo(repo_path):
        return {"from_version": from_version["commit_hash"] if from_version else None, "to_version": None,
                "added": [], "removed": [], "renamed": [], "modified": []}
    to_commit = get_current_commit(repo_path)
    if from_version is None or from_version["commit_hash"] == to_commit:
        return {"from_version": None, "to_version": to_commit, "added": [], "removed": [], "renamed": [], "modified": []}
    version_id = record_version(conn, to_commit, utc_now())
    changes = {"added": [], "removed": [], "renamed": [], "modified": []}
    for changed_path in get_changed_files(repo_path, from_version["commit_hash"], to_commit):
        if not changed_path.endswith(".py"):
            continue
        old_file = _file_row(conn, repo_path, changed_path)
        old_symbols = [] if old_file is None else [dict(row) for row in conn.execute(
            "SELECT * FROM symbols WHERE file_id = ? AND status = 'active'", (old_file["id"],)
        ).fetchall()]
        source_path = Path(repo_path) / changed_path
        if source_path.exists():
            parsed = parse_file(str(source_path))
            file_id = upsert_file(conn, parsed.file_path, parsed.content_hash)
            new_symbols = _upsert_parsed_symbols(conn, file_id, parsed.symbols)
        else:
            new_symbols = []
        file_changes = process_version_changes(conn, old_symbols, new_symbols, version_id, {})
        for kind, symbols in file_changes.items():
            changes[kind].extend(symbols)
    recompute_centrality(conn)
    mark_bm25_dirty(conn)
    return {"from_version": from_version["commit_hash"], "to_version": to_commit, **changes}

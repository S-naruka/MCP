"""MCP handler for reporting persisted version changes."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from src.graph.centrality import recompute_centrality
from src.graph.schema import utc_now
from src.graph.store import (
    get_file_by_path, mark_bm25_dirty, resolve_call_edges, retire_call_edges,
    upsert_file, upsert_symbol,
)
from src.llm.file_summary import render_file_summary
from src.parser.ast_parser import parse_file
from src.search.embeddings import embed_text
from src.search.vector_store import upsert_embedding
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
        symbol_id = upsert_symbol(
            conn, file_id, symbol, class_ids.get(symbol.parent_name), commit=False
        )
        ids.append(symbol_id)
        if symbol.type == "class":
            class_ids[symbol.name] = symbol_id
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
    root = Path(repo_path).resolve()
    model = os.environ.get("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    with conn:
        version_id = record_version(conn, to_commit, utc_now(), commit=False)
        old_symbols: list[dict[str, Any]] = []
        new_symbols: list[dict[str, Any]] = []
        changed_files: list[tuple[int, Any, set[int], list[dict[str, Any]]]] = []
        captured_file_ids: set[int] = set()

        changed_paths = [
            path for path in get_changed_files(repo_path, from_version["commit_hash"], to_commit)
            if path.endswith(".py")
        ]
        for changed_path in changed_paths:
            old_file = _file_row(conn, repo_path, changed_path)
            prior: list[dict[str, Any]] = []
            if old_file is not None:
                captured_file_ids.add(int(old_file["id"]))
                prior = [dict(row) for row in conn.execute(
                    "SELECT * FROM symbols WHERE file_id = ? AND status = 'active'", (old_file["id"],)
                ).fetchall()]
                old_symbols.extend(prior)

            source_path = (root / changed_path).resolve()
            if not source_path.is_relative_to(root):
                raise ValueError(f"Git returned a path outside the repository: {changed_path}")
            if not source_path.exists():
                continue
            parsed = parse_file(str(source_path))
            file_id = upsert_file(conn, parsed.file_path, parsed.content_hash, commit=False)
            fresh = _upsert_parsed_symbols(conn, file_id, parsed.symbols)
            new_symbols.extend(fresh)
            conn.execute("UPDATE files SET file_summary = ? WHERE id = ?", (render_file_summary(parsed), file_id))
            changed_files.append((file_id, parsed, {int(row["id"]) for row in prior}, fresh))

        # --name-only reports only the destination of a detected Git rename. Add
        # indexed paths that disappeared so exact-hash matching sees both sides.
        for row in conn.execute("SELECT id, file_path FROM files").fetchall():
            file_id = int(row["id"])
            if file_id in captured_file_ids:
                continue
            file_path = Path(row["file_path"])
            try:
                belongs_to_repo = file_path.resolve().is_relative_to(root)
            except (OSError, ValueError):
                belongs_to_repo = False
            if belongs_to_repo and not file_path.exists():
                old_symbols.extend(dict(symbol) for symbol in conn.execute(
                    "SELECT * FROM symbols WHERE file_id = ? AND status = 'active'", (file_id,)
                ).fetchall())

        changes = process_version_changes(
            conn, old_symbols, new_symbols, version_id, {}, commit=False
        )
        for file_id, parsed, old_ids, fresh in changed_files:
            stable_ids = old_ids & {int(symbol["id"]) for symbol in fresh}
            retire_call_edges(conn, stable_ids, commit=False)
            resolve_call_edges(conn, file_id, parsed.symbols, commit=False)
            for symbol in fresh:
                text = " ".join(
                    value for value in (symbol.get("signature"), symbol.get("raw_docstring")) if value
                )
                upsert_embedding(
                    conn, int(symbol["id"]), embed_text(text, model, host), commit=False
                )

        recompute_centrality(conn, commit=False)
        mark_bm25_dirty(conn, commit=False)
    return {"from_version": from_version["commit_hash"], "to_version": to_commit, **changes}

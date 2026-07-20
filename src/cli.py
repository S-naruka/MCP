"""Command-line indexing and embedding-recovery workflows."""

from __future__ import annotations

import argparse
import fnmatch
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.graph.centrality import recompute_centrality
from src.graph.schema import create_vec_symbols, drop_vec_symbols, get_connection, get_db_path, init_schema, set_meta, utc_now
from src.graph.store import (
    get_file_by_path, mark_bm25_dirty, resolve_call_edges, retire_call_edges,
    upsert_file, upsert_symbol,
)
from src.llm.changelog import generate_changelog_note
from src.llm.file_summary import render_file_summary
from src.parser.ast_parser import parse_file
from src.search.embeddings import check_embedding_model, embed_text, probe_embedding_dim
from src.search.vector_store import upsert_embedding
from src.versioning.git_diff import get_current_commit, is_git_repo
from src.versioning.tombstone import process_version_changes
from src.versioning.version_store import record_version


def _ignored(path: Path, repo_path: Path, patterns: list[str]) -> bool:
    relative = path.relative_to(repo_path).as_posix()
    return any(fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(path.name, pattern) for pattern in patterns)


def _python_files(repo_path: Path) -> list[Path]:
    patterns = []
    gitignore = repo_path / ".gitignore"
    if gitignore.exists():
        patterns = [line.strip().rstrip("/") for line in gitignore.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#") and not line.startswith("!")]
    files = []
    for directory, dirnames, filenames in os.walk(repo_path):
        current = Path(directory)
        dirnames[:] = [name for name in dirnames if name not in {".git", ".venv", "__pycache__"}
                         and not _ignored(current / name, repo_path, patterns)]
        files.extend(current / name for name in filenames if name.endswith(".py")
                     and not _ignored(current / name, repo_path, patterns))
    return sorted(files)


def _upsert_symbols(conn: sqlite3.Connection, file_id: int, parsed_symbols: list[Any]) -> list[dict[str, Any]]:
    class_ids: dict[str, int] = {}
    symbol_ids = []
    for parsed_symbol in parsed_symbols:
        symbol_id = upsert_symbol(
            conn, file_id, parsed_symbol, class_ids.get(parsed_symbol.parent_name), commit=False
        )
        symbol_ids.append(symbol_id)
        if parsed_symbol.type == "class":
            class_ids[parsed_symbol.name] = symbol_id
    if not symbol_ids:
        return []
    placeholders = ", ".join("?" for _ in symbol_ids)
    return [dict(row) for row in conn.execute(
        f"SELECT * FROM symbols WHERE id IN ({placeholders})", tuple(symbol_ids)
    ).fetchall()]


def _embed_symbol(conn: sqlite3.Connection, symbol: dict[str, Any], model: str, host: str) -> None:
    text = " ".join(value for value in (symbol.get("signature"), symbol.get("raw_docstring")) if value)
    upsert_embedding(conn, int(symbol["id"]), embed_text(text, model, host), commit=False)


def index_repository(repo_path: str, db_path: Path | None = None) -> dict[str, Any]:
    """Run the synchronous indexing pipeline and return its printed-summary values."""
    load_dotenv()
    root = Path(repo_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Repository path does not exist: {repo_path}")
    conn = get_connection(db_path or get_db_path(str(root)))
    init_schema(conn)
    embedding_model = os.environ.get("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    check_embedding_model(conn, embedding_model, host)
    started = time.monotonic()
    commit = get_current_commit(str(root)) if is_git_repo(str(root)) else f"working-tree-{int(time.time())}"
    changes = {"added": [], "removed": [], "renamed": [], "modified": []}
    indexed_files = indexed_symbols = 0
    try:
        with conn:
            version_id = record_version(conn, commit, utc_now(), commit=False)
            old_symbols: list[dict[str, Any]] = []
            new_symbols: list[dict[str, Any]] = []
            changed_files: list[tuple[int, Any, set[int], list[dict[str, Any]]]] = []
            current_paths = {str(path) for path in _python_files(root)}

            for row in conn.execute("SELECT id, file_path FROM files").fetchall():
                file_path = Path(row["file_path"])
                try:
                    belongs_to_repo = file_path.resolve().is_relative_to(root)
                except (OSError, ValueError):
                    belongs_to_repo = False
                if belongs_to_repo and str(file_path) not in current_paths:
                    old_symbols.extend(dict(symbol) for symbol in conn.execute(
                        "SELECT * FROM symbols WHERE file_id = ? AND status = 'active'", (row["id"],)
                    ).fetchall())

            for path_text in sorted(current_paths):
                parsed = parse_file(path_text)
                existing_file = get_file_by_path(conn, parsed.file_path)
                if existing_file and existing_file["content_hash"] == parsed.content_hash:
                    continue
                prior = [] if existing_file is None else [dict(row) for row in conn.execute(
                    "SELECT * FROM symbols WHERE file_id = ? AND status = 'active'", (existing_file["id"],)
                ).fetchall()]
                old_symbols.extend(prior)
                file_id = upsert_file(conn, parsed.file_path, parsed.content_hash, commit=False)
                fresh = _upsert_symbols(conn, file_id, parsed.symbols)
                new_symbols.extend(fresh)
                conn.execute("UPDATE files SET file_summary = ? WHERE id = ?", (render_file_summary(parsed), file_id))
                changed_files.append((file_id, parsed, {int(row["id"]) for row in prior}, fresh))
                indexed_files += 1
                indexed_symbols += len(fresh)

            changes = process_version_changes(
                conn, old_symbols, new_symbols, version_id, {}, commit=False
            )
            for file_id, parsed, old_ids, fresh in changed_files:
                stable_ids = old_ids & {int(symbol["id"]) for symbol in fresh}
                retire_call_edges(conn, stable_ids, commit=False)
                resolve_call_edges(conn, file_id, parsed.symbols, commit=False)
                for symbol in fresh:
                    _embed_symbol(conn, symbol, embedding_model, host)

            recompute_centrality(conn, commit=False)
            mark_bm25_dirty(conn, commit=False)
            note = generate_changelog_note(
                conn, **changes,
                model=os.environ.get("SUMMARY_MODEL", "qwen2.5-coder:7b"), host=host,
            )
            conn.execute("UPDATE versions SET changelog_note = ? WHERE id = ?", (note, version_id))
    except Exception:
        conn.close()
        raise
    result = {"files_indexed": indexed_files, "symbols_found": indexed_symbols,
              "elapsed_seconds": round(time.monotonic() - started, 2), "commit": commit}
    conn.close()
    return result


def reindex_embeddings(repo_path: str, db_path: Path | None = None) -> int:
    """Recreate vec_symbols for the configured model without parsing or LLM generation."""
    load_dotenv()
    conn = get_connection(db_path or get_db_path(repo_path))
    init_schema(conn)
    model = os.environ.get("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    dimension = probe_embedding_dim(model, host)
    drop_vec_symbols(conn)
    create_vec_symbols(conn, dimension)
    rows = conn.execute("SELECT id, signature, raw_docstring FROM symbols WHERE status = 'active'").fetchall()
    for row in rows:
        text = " ".join(value for value in (row["signature"], row["raw_docstring"]) if value)
        upsert_embedding(conn, int(row["id"]), embed_text(text, model, host))
    set_meta(conn, "embedding_model", model)
    set_meta(conn, "embedding_dim", str(dimension))
    conn.close()
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(prog="codebase-intel")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("index", "reindex-embeddings"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("repo_path")
    args = parser.parse_args()
    if args.command == "index":
        result = index_repository(args.repo_path)
        print(f"Indexed {result['files_indexed']} files and {result['symbols_found']} symbols in {result['elapsed_seconds']}s.")
    else:
        count = reindex_embeddings(args.repo_path)
        print(f"Re-indexed embeddings for {count} symbols.")


if __name__ == "__main__":
    main()

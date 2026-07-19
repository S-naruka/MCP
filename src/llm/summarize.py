"""Lazy, content-hash-cached symbol summaries."""

from __future__ import annotations

import os
import sqlite3
import json
from pathlib import Path
from typing import Any

from src.graph.schema import utc_now
from src.graph.store import mark_bm25_dirty
from .local import generate as local_generate
from .remote import generate as remote_generate


def _context_names(conn: sqlite3.Connection, symbol_id: int) -> tuple[list[str], list[str]]:
    callers = conn.execute(
        "SELECT DISTINCT symbols.name FROM edges JOIN symbols ON symbols.id = edges.source_id "
        "WHERE edges.target_id = ? AND edges.edge_type = 'calls' AND edges.is_historical = 0 "
        "ORDER BY symbols.name",
        (symbol_id,),
    ).fetchall()
    callees = conn.execute(
        "SELECT DISTINCT symbols.name FROM edges JOIN symbols ON symbols.id = edges.target_id "
        "WHERE edges.source_id = ? AND edges.edge_type = 'calls' AND edges.is_historical = 0 "
        "ORDER BY symbols.name",
        (symbol_id,),
    ).fetchall()
    return [row["name"] for row in callers], [row["name"] for row in callees]


def _source_snippet(conn: sqlite3.Connection, symbol: dict[str, Any]) -> str:
    """Read a bounded source span for a symbol without persisting source in SQLite."""
    file_path = symbol.get("file_path")
    if not file_path:
        row = conn.execute(
            "SELECT files.file_path FROM symbols JOIN files ON files.id = symbols.file_id "
            "WHERE symbols.id = ?",
            (symbol["id"],),
        ).fetchone()
        file_path = row["file_path"] if row else None
    if not file_path:
        return "Source code unavailable."
    try:
        lines = Path(file_path).read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(0, int(symbol["start_line"]) - 1)
        end = min(len(lines), int(symbol["end_line"]))
        snippet = "\n".join(lines[start:end])
    except (OSError, TypeError, ValueError, KeyError):
        return "Source code unavailable."
    if not snippet:
        return "Source code unavailable."
    return snippet[:12_000]


def _prompt(conn: sqlite3.Connection, symbol: dict[str, Any]) -> str:
    callers, callees = _context_names(conn, int(symbol["id"]))
    source = _source_snippet(conn, symbol)
    return (
        "Respond ONLY with a JSON object having exactly these string keys: purpose, mechanics, returns. "
        "Each value must be one concise factual sentence based only on the supplied source and metadata. "
        "purpose explains the responsibility and inputs; mechanics explains concrete implementation details "
        "such as database tables, filters, joins, cache logic, transformations, or side effects; returns "
        "explains the Python return value or final observable result. Accurately distinguish SQL rows from "
        "Python values constructed from those rows. Never add caveats, absence claims, caller/callee lists, "
        "or facts not present in the source.\n\n"
        f"Symbol: {symbol['name']}\n"
        f"Signature: {symbol.get('signature') or 'unavailable'}\n"
        f"Docstring: {symbol.get('raw_docstring') or 'none'}\n"
        f"Source code:\n```python\n{source}\n```\n"
        f"Caller names (context only): {', '.join(callers) or 'none'}\n"
        f"Callee names (context only): {', '.join(callees) or 'none'}"
    )


def _format_structured_summary(response: str) -> str:
    """Validate the model's JSON contract and render stable, readable summary sections."""
    candidate = response.strip()
    if candidate.startswith("```"):
        candidate = candidate.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(candidate)
        values = [payload[key].strip() for key in ("purpose", "mechanics", "returns")]
    except (json.JSONDecodeError, KeyError, AttributeError, TypeError):
        # Preserve a provider response rather than discarding a usable explanation.
        return response.strip()
    if not all(values):
        return response.strip()
    return f"Purpose: {values[0]}\nMechanics: {values[1]}\nReturns: {values[2]}"


def get_or_generate_summary(
    conn: sqlite3.Connection,
    symbol: dict[str, Any],
    force_refresh: bool = False,
    model: str | None = None,
    host: str | None = None,
) -> tuple[str, bool]:
    """Return a cached summary or generate and cache one by the symbol content hash."""
    content_hash = symbol["content_hash"]
    if not force_refresh:
        cached = conn.execute(
            "SELECT summary FROM summary_cache WHERE content_hash = ?", (content_hash,)
        ).fetchone()
        if cached:
            return cached["summary"], True

    host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    prompt = _prompt(conn, symbol)
    if os.environ.get("USE_REMOTE_SUMMARIES", "false").strip().lower() == "true":
        model = model or os.environ.get("REMOTE_SUMMARY_MODEL", "gemini-1.5-flash")
        summary = _format_structured_summary(remote_generate(prompt, model))
    else:
        model = model or os.environ.get("SUMMARY_MODEL", "qwen2.5-coder:7b")
        summary = _format_structured_summary(local_generate(prompt, model, host, json_mode=True))
    conn.execute(
        "INSERT INTO summary_cache (content_hash, summary, model_used, created_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(content_hash) DO UPDATE SET summary = excluded.summary, "
        "model_used = excluded.model_used, created_at = excluded.created_at",
        (content_hash, summary, model, utc_now()),
    )
    conn.execute("UPDATE symbols SET has_summary = 1 WHERE id = ?", (symbol["id"],))
    conn.commit()
    mark_bm25_dirty(conn)
    return summary, False

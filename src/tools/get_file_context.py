"""MCP handler for instant, zero-LLM file context."""

from __future__ import annotations

import sqlite3
from typing import Any

from src.graph.store import get_file_by_path, get_symbols_for_file


def _imports_from_summary(summary: str | None) -> list[str]:
    if not summary:
        return []
    line = next((line for line in summary.splitlines() if line.startswith("Imports: ")), "")
    contents = line.removeprefix("Imports: ").strip()
    return [] if not contents or contents == "none" else [item.strip() for item in contents.split(",")]


async def get_file_context(conn: sqlite3.Connection, file_path: str) -> dict[str, Any]:
    """Return the stored deterministic file summary and its symbols without LLM use."""
    file_row = get_file_by_path(conn, file_path)
    if file_row is None:
        raise ValueError(f"File is not indexed: {file_path}")
    symbols = get_symbols_for_file(conn, int(file_row["id"]))
    summary = file_row.get("file_summary")
    if not summary:
        summary_lines = [f"File: {file_path}", "Imports: none", "", "Symbols:"]
        summary_lines.extend(
            f"  - {symbol['name']} ({symbol['type']}): "
            f"{(symbol['raw_docstring'] or 'no docstring').splitlines()[0]}"
            for symbol in symbols
        )
        summary = "\n".join(summary_lines)
    return {
        "file_path": file_path,
        "file_summary": summary,
        "symbols": [{"name": symbol["name"], "signature": symbol["signature"]} for symbol in symbols],
        "imports": _imports_from_summary(file_row.get("file_summary") or summary),
    }

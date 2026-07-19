"""MCP handler for a lazy function explanation and fresh graph context."""

from __future__ import annotations

import sqlite3
from typing import Any

from src.graph.store import get_symbol_by_name
from src.llm.summarize import get_or_generate_summary


def _context(conn: sqlite3.Connection, symbol_id: int) -> str:
    callers = conn.execute(
        "SELECT DISTINCT symbols.name FROM edges JOIN symbols ON symbols.id = edges.source_id "
        "WHERE edges.target_id = ? AND edges.edge_type = 'calls' AND edges.is_historical = 0 ORDER BY symbols.name",
        (symbol_id,),
    ).fetchall()
    callees = conn.execute(
        "SELECT DISTINCT symbols.name FROM edges JOIN symbols ON symbols.id = edges.target_id "
        "WHERE edges.source_id = ? AND edges.edge_type = 'calls' AND edges.is_historical = 0 ORDER BY symbols.name",
        (symbol_id,),
    ).fetchall()
    return f"Callers: [{', '.join(row['name'] for row in callers)}]\nCallees: [{', '.join(row['name'] for row in callees)}]"


async def explain_function(
    conn: sqlite3.Connection, symbol_name: str, force_refresh: bool = False
) -> dict[str, Any]:
    """Explain one indexed symbol with a cached summary and non-cached graph context."""
    symbol = get_symbol_by_name(conn, symbol_name)
    if symbol is None:
        raise ValueError(f"Symbol is not indexed: {symbol_name}")
    summary, cached = get_or_generate_summary(conn, symbol, force_refresh=force_refresh)
    return {
        "symbol_name": symbol_name, "summary": summary,
        "architectural_context": _context(conn, int(symbol["id"])), "cached": cached,
    }

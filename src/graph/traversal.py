"""Iterative graph traversal used by the trace_dependencies MCP tool."""

from __future__ import annotations

import sqlite3
from typing import Any

from .store import get_symbol_by_name


def _symbols_by_id(conn: sqlite3.Connection, ids: set[int]) -> dict[int, dict[str, Any]]:
    if not ids:
        return {}
    placeholders = ", ".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT symbols.*, files.file_path FROM symbols JOIN files ON files.id = symbols.file_id "
        f"WHERE symbols.id IN ({placeholders})", tuple(ids)
    ).fetchall()
    return {row["id"]: dict(row) for row in rows}


def trace_dependencies(
    conn: sqlite3.Connection,
    symbol_name: str,
    direction: str = "both",
    depth: int = 1,
    include_tombstones: bool = False,
) -> dict[str, Any]:
    """Trace call graph neighbours using breadth-first traversal.

    A single edges query is issued per depth level, even when both caller and
    callee directions are requested.
    """
    if direction not in {"callers", "callees", "both"}:
        raise ValueError("direction must be 'callers', 'callees', or 'both'")
    if depth < 0:
        raise ValueError("depth must be non-negative")

    root = get_symbol_by_name(conn, symbol_name)
    result: dict[str, Any] = {"symbol_name": symbol_name, "callers": [], "callees": []}
    if root is None or depth == 0:
        return result

    root_id = root["id"]
    caller_frontier = {root_id} if direction in {"callers", "both"} else set()
    callee_frontier = {root_id} if direction in {"callees", "both"} else set()
    caller_seen, callee_seen = {root_id}, {root_id}
    caller_ids, callee_ids = set(), set()

    for _ in range(depth):
        frontier = caller_frontier | callee_frontier
        if not frontier:
            break
        placeholders = ", ".join("?" for _ in frontier)
        historical_filter = "" if include_tombstones else " AND is_historical = 0"
        edges = conn.execute(
            f"SELECT source_id, target_id FROM edges WHERE edge_type = 'calls'{historical_filter} "
            f"AND (source_id IN ({placeholders}) OR target_id IN ({placeholders}))",
            tuple(frontier) * 2,
        ).fetchall()

        next_callers, next_callees = set(), set()
        for edge in edges:
            if edge["target_id"] in caller_frontier and edge["source_id"] not in caller_seen:
                next_callers.add(edge["source_id"])
            if edge["source_id"] in callee_frontier and edge["target_id"] not in callee_seen:
                next_callees.add(edge["target_id"])
        caller_ids.update(next_callers)
        callee_ids.update(next_callees)
        caller_seen.update(next_callers)
        callee_seen.update(next_callees)
        caller_frontier, callee_frontier = next_callers, next_callees

    result["callers"] = list(_symbols_by_id(conn, caller_ids).values())
    result["callees"] = list(_symbols_by_id(conn, callee_ids).values())
    return result

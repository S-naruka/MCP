"""MCP handler for dependency traversal."""

from __future__ import annotations

import sqlite3
from typing import Any

from src.graph.traversal import trace_dependencies as _trace_dependencies


async def trace_dependencies(
    conn: sqlite3.Connection, symbol_name: str, direction: str = "both", depth: int = 1,
    include_tombstones: bool = False,
) -> dict[str, Any]:
    return _trace_dependencies(conn, symbol_name, direction, depth, include_tombstones)

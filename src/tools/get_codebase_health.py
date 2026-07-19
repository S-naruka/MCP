"""MCP handler for lightweight index health metrics."""

from __future__ import annotations

import sqlite3


async def get_codebase_health(conn: sqlite3.Connection) -> dict[str, int | float]:
    """Report index counts; summary coverage is organic lazy coverage, not crawler progress."""
    files = conn.execute("SELECT COUNT(*) AS count FROM files").fetchone()["count"]
    symbols = conn.execute("SELECT COUNT(*) AS count FROM symbols").fetchone()["count"]
    active = conn.execute(
        "SELECT COUNT(*) AS count, COALESCE(SUM(has_summary), 0) AS summarized "
        "FROM symbols WHERE status = 'active'"
    ).fetchone()
    tombstones = conn.execute("SELECT COUNT(*) AS count FROM symbols WHERE status = 'removed'").fetchone()["count"]
    renames = conn.execute("SELECT COUNT(*) AS count FROM version_diffs WHERE change_type = 'renamed'").fetchone()["count"]
    percent = 100.0 * active["summarized"] / active["count"] if active["count"] else 0.0
    return {"files_indexed": files, "symbols_tracked": symbols, "summaries_ready_percent": percent,
            "tombstones_tracked": tombstones, "renames_tracked": renames}

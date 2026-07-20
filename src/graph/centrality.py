"""In-degree centrality calculation for active call-graph symbols."""

from __future__ import annotations

import sqlite3


def recompute_centrality(conn: sqlite3.Connection, *, commit: bool = True) -> None:
    """Recompute normalized incoming-call centrality for all active symbols."""
    conn.execute("UPDATE symbols SET centrality_score = 0 WHERE status = 'active'")
    rows = conn.execute(
        "SELECT edges.target_id, COUNT(*) AS in_degree FROM edges "
        "JOIN symbols ON symbols.id = edges.target_id "
        "WHERE edges.edge_type = 'calls' AND edges.is_historical = 0 "
        "AND symbols.status = 'active' GROUP BY edges.target_id"
    ).fetchall()
    active_degrees = {row["target_id"]: row["in_degree"] for row in rows}
    if not active_degrees:
        if commit:
            conn.commit()
        return
    minimum, maximum = min(active_degrees.values()), max(active_degrees.values())
    for symbol_id, in_degree in active_degrees.items():
        score = 1.0 if minimum == maximum else (in_degree - minimum) / (maximum - minimum)
        conn.execute("UPDATE symbols SET centrality_score = ? WHERE id = ?", (score, symbol_id))
    if commit:
        conn.commit()

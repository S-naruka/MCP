"""sqlite-vec persistence and nearest-neighbour lookup."""

from __future__ import annotations

import sqlite3

import sqlite_vec


def upsert_embedding(
    conn: sqlite3.Connection, symbol_id: int, embedding: list[float], *, commit: bool = True
) -> None:
    """Insert or replace the vector for a symbol."""
    # sqlite-vec virtual tables do not implement SQLite's OR REPLACE conflict
    # behavior reliably; delete explicitly before inserting a refreshed vector.
    conn.execute("DELETE FROM vec_symbols WHERE symbol_id = ?", (symbol_id,))
    conn.execute(
        "INSERT INTO vec_symbols (symbol_id, embedding) VALUES (?, ?)",
        (symbol_id, sqlite_vec.serialize_float32(embedding)),
    )
    if commit:
        conn.commit()


def vector_search(
    conn: sqlite3.Connection, query_embedding: list[float], top_k: int
) -> list[tuple[int, float]]:
    """Return nearest symbol ids and sqlite-vec distances in ascending order."""
    if top_k <= 0:
        return []
    removed_count = int(conn.execute(
        "SELECT COUNT(*) AS count FROM symbols WHERE status = 'removed'"
    ).fetchone()["count"])
    rows = conn.execute(
        "SELECT symbol_id, distance FROM vec_symbols WHERE embedding MATCH ? AND k = ? "
        "ORDER BY distance",
        (sqlite_vec.serialize_float32(query_embedding), top_k + removed_count),
    ).fetchall()
    candidate_ids = [int(row["symbol_id"]) for row in rows]
    if not candidate_ids:
        return []
    placeholders = ", ".join("?" for _ in candidate_ids)
    active_ids = {
        int(row["id"])
        for row in conn.execute(
            f"SELECT id FROM symbols WHERE status = 'active' AND id IN ({placeholders})",
            tuple(candidate_ids),
        )
    }
    return [
        (int(row["symbol_id"]), float(row["distance"]))
        for row in rows if int(row["symbol_id"]) in active_ids
    ][:top_k]

"""sqlite-vec persistence and nearest-neighbour lookup."""

from __future__ import annotations

import sqlite3

import sqlite_vec


def upsert_embedding(conn: sqlite3.Connection, symbol_id: int, embedding: list[float]) -> None:
    """Insert or replace the vector for a symbol."""
    conn.execute(
        "INSERT OR REPLACE INTO vec_symbols (symbol_id, embedding) VALUES (?, ?)",
        (symbol_id, sqlite_vec.serialize_float32(embedding)),
    )
    conn.commit()


def vector_search(
    conn: sqlite3.Connection, query_embedding: list[float], top_k: int
) -> list[tuple[int, float]]:
    """Return nearest symbol ids and sqlite-vec distances in ascending order."""
    if top_k <= 0:
        return []
    rows = conn.execute(
        "SELECT symbol_id, distance FROM vec_symbols WHERE embedding MATCH ? AND k = ? "
        "ORDER BY distance",
        (sqlite_vec.serialize_float32(query_embedding), top_k),
    ).fetchall()
    return [(int(row["symbol_id"]), float(row["distance"])) for row in rows]

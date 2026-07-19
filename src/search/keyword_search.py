"""Lazy per-database BM25 index for indexed symbol text."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from src.graph.schema import get_meta, set_meta


@dataclass
class _Index:
    bm25: BM25Okapi | None
    symbol_ids: list[int]


_INDICES: dict[str, _Index] = {}


def _connection_key(conn: sqlite3.Connection) -> str:
    row = conn.execute("PRAGMA database_list").fetchone()
    return str(row[2]) if row and row[2] else f"connection:{id(conn)}"


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_]+", text.lower())


def get_corpus_texts(conn: sqlite3.Connection) -> list[tuple[int, str]]:
    """Return searchable text for active symbols, including any cached summaries."""
    rows = conn.execute(
        "SELECT symbols.id, symbols.signature, symbols.raw_docstring, symbols.has_summary, "
        "summary_cache.summary FROM symbols LEFT JOIN summary_cache "
        "ON summary_cache.content_hash = symbols.content_hash "
        "WHERE symbols.status = 'active' ORDER BY symbols.id"
    ).fetchall()
    return [
        (
            int(row["id"]),
            " ".join(
                value for value in (
                    row["signature"] or "",
                    row["raw_docstring"] or "",
                    row["summary"] if row["has_summary"] and row["summary"] else "",
                ) if value
            ),
        )
        for row in rows
    ]


def build_bm25_index(conn: sqlite3.Connection) -> tuple[BM25Okapi | None, list[int]]:
    """Build and cache a BM25 index for this database connection."""
    corpus = get_corpus_texts(conn)
    symbol_ids = [symbol_id for symbol_id, _ in corpus]
    tokenized = [_tokenize(text) for _, text in corpus]
    bm25 = BM25Okapi(tokenized) if tokenized else None
    _INDICES[_connection_key(conn)] = _Index(bm25=bm25, symbol_ids=symbol_ids)
    set_meta(conn, "bm25_dirty", "0")
    return bm25, symbol_ids


def bm25_search(conn: sqlite3.Connection, query: str, top_k: int) -> list[tuple[int, float]]:
    """Search the lazily rebuilt BM25 index and return descending-scored hits."""
    if top_k <= 0:
        return []
    key = _connection_key(conn)
    index = _INDICES.get(key)
    if index is None or get_meta(conn, "bm25_dirty") == "1":
        build_bm25_index(conn)
        index = _INDICES[key]
    if index.bm25 is None:
        return []
    scores = index.bm25.get_scores(_tokenize(query))
    ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
    return [
        (index.symbol_ids[position], float(score))
        for position, score in ranked[:top_k]
        if score > 0
    ]

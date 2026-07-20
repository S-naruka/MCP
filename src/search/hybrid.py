"""Hybrid vector/BM25 search fused with RRF and bounded centrality reranking."""

from __future__ import annotations

import sqlite3
from typing import Any

from .embeddings import embed_text
from .keyword_search import bm25_search
from .vector_store import vector_search


_RRF_K = 60


def hybrid_search(
    conn: sqlite3.Connection, query: str, top_k: int, model: str, host: str
) -> list[dict[str, Any]]:
    """Fuse vector and keyword rankings, then apply at most a 15% static nudge."""
    if top_k <= 0:
        return []
    vector_results = vector_search(conn, embed_text(query, model, host), top_k)
    keyword_results = bm25_search(conn, query, top_k)
    rrf_scores: dict[int, float] = {}
    for ranking in (vector_results, keyword_results):
        for rank, (symbol_id, _) in enumerate(ranking, start=1):
            rrf_scores[symbol_id] = rrf_scores.get(symbol_id, 0.0) + 1 / (_RRF_K + rank)
    if not rrf_scores:
        return []

    ids = tuple(rrf_scores)
    placeholders = ", ".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT symbols.*, files.file_path FROM symbols JOIN files ON files.id = symbols.file_id "
        f"WHERE symbols.status = 'active' AND symbols.id IN ({placeholders})", ids
    ).fetchall()
    results = []
    for row in rows:
        score = rrf_scores[row["id"]] * (1 + 0.15 * float(row["centrality_score"] or 0))
        result = dict(row)
        result["score"] = score
        results.append(result)
    return sorted(results, key=lambda result: result["score"], reverse=True)[:top_k]

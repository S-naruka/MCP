"""MCP handler for hybrid codebase search."""

from __future__ import annotations

import os
import sqlite3
from typing import Any

from src.llm.summarize import get_or_generate_summary
from src.search.hybrid import hybrid_search


async def search_codebase(conn: sqlite3.Connection, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Search and lazily summarize at most ``top_k`` matching symbols."""
    results = hybrid_search(
        conn, query, top_k,
        os.environ.get("EMBEDDING_MODEL", "qwen3-embedding:0.6b"),
        os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
    )
    response = []
    for symbol in results:
        summary = symbol.get("raw_docstring") or ""
        if not symbol.get("has_summary"):
            summary, _ = get_or_generate_summary(conn, symbol)
        else:
            cached = conn.execute(
                "SELECT summary FROM summary_cache WHERE content_hash = ?", (symbol["content_hash"],)
            ).fetchone()
            summary = cached["summary"] if cached else summary
        response.append({
            "symbol_id": symbol["id"], "name": symbol["name"], "type": symbol["type"],
            "file_path": symbol["file_path"], "status": symbol["status"],
            "summary_or_docstring": summary, "score": symbol["score"],
        })
    return response

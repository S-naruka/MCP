"""Ollama embedding helpers and embedding-model compatibility checks."""

from __future__ import annotations

import sqlite3

import ollama

from src.graph.schema import create_vec_symbols, get_meta, set_meta


def _embed(model: str, host: str, text: str) -> list[float]:
    response = ollama.Client(host=host).embed(model=model, input=text)
    if not response.embeddings or not response.embeddings[0]:
        raise RuntimeError(f"Ollama returned no embedding for model '{model}'.")
    return list(response.embeddings[0])


def probe_embedding_dim(model: str, host: str) -> int:
    """Return the model's actual embedding dimension; it is never hard-coded."""
    return len(_embed(model, host, "codebase-intelligence dimension probe"))


def embed_text(text: str, model: str, host: str) -> list[float]:
    """Embed one text value through the configured Ollama endpoint."""
    return _embed(model, host, text)


def check_embedding_model(conn: sqlite3.Connection, model: str, host: str) -> None:
    """Ensure the vector table is compatible with the configured embedding model."""
    dimension = probe_embedding_dim(model, host)
    previous_model = get_meta(conn, "embedding_model")
    previous_dimension = get_meta(conn, "embedding_dim")

    if previous_model and previous_model != model and previous_dimension:
        old_dimension = int(previous_dimension)
        if old_dimension != dimension:
            raise RuntimeError(
                f"Embedding model changed from {previous_model} to {model} "
                f"(dim {old_dimension} → {dimension}). Run: "
                "uv run codebase-intel reindex-embeddings"
            )

    table_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'vec_symbols'"
    ).fetchone()
    if not table_exists:
        create_vec_symbols(conn, dimension)

    set_meta(conn, "embedding_model", model)
    set_meta(conn, "embedding_dim", str(dimension))

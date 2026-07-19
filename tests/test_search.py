from unittest.mock import patch

from src.graph.schema import create_vec_symbols, get_connection, get_meta, init_schema
from src.graph.store import mark_bm25_dirty, upsert_file, upsert_symbol
from src.parser.ast_parser import parse_source
from src.search.hybrid import hybrid_search
from src.search.keyword_search import bm25_search
from src.search.vector_store import upsert_embedding, vector_search


def _database(tmp_path):
    conn = get_connection(tmp_path / "search.db")
    init_schema(conn)
    create_vec_symbols(conn, 3)
    parsed = parse_source(
        'def parse_python_file(path):\n    """Parse Python source."""\n    return path\n\n'
        'def render_html(page):\n    """Render markup."""\n    return page\n\n'
        'def unrelated_task(value):\n    """Perform an unrelated task."""\n    return value\n'
    )
    file_id = upsert_file(conn, "search.py", parsed.content_hash)
    ids = [upsert_symbol(conn, file_id, symbol) for symbol in parsed.symbols]
    for symbol_id, vector in zip(ids, ([1, 0, 0], [0, 1, 0], [0, 0, 1])):
        upsert_embedding(conn, symbol_id, vector)
    return conn, ids


def test_vector_and_bm25_search_rebuilds_dirty_index(tmp_path):
    conn, ids = _database(tmp_path)
    try:
        assert vector_search(conn, [0.9, 0.1, 0], 2)[0][0] == ids[0]
        mark_bm25_dirty(conn)
        assert bm25_search(conn, "parse Python source", 2)[0][0] == ids[0]
        assert get_meta(conn, "bm25_dirty") == "0"
    finally:
        conn.close()


def test_hybrid_search_applies_at_most_fifteen_percent_centrality_nudge(tmp_path):
    conn, ids = _database(tmp_path)
    try:
        conn.execute("UPDATE symbols SET centrality_score = 1 WHERE id = ?", (ids[0],))
        conn.commit()
        with patch("src.search.hybrid.embed_text", return_value=[1, 0, 0]):
            results = hybrid_search(conn, "parse Python source", 2, "unused", "unused")
        base_rrf = 2 / 61
        assert results[0]["id"] == ids[0]
        assert base_rrf < results[0]["score"] <= base_rrf * 1.15
    finally:
        conn.close()

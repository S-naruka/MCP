"""Phase 4 exit test: vectors, lazy BM25, and hybrid RRF search."""

from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.schema import create_vec_symbols, get_connection, get_meta, init_schema
from src.graph.store import mark_bm25_dirty, upsert_file, upsert_symbol
from src.parser.ast_parser import parse_source
from src.search.hybrid import hybrid_search
from src.search.keyword_search import bm25_search
from src.search.vector_store import upsert_embedding, vector_search


def check(label: str, condition: bool) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        raise SystemExit(f"[FAIL] {label}")


def main() -> None:
    source = parse_source(
        'def parse_python_file(path):\n    """Parse a Python file into symbols."""\n    return path\n\n'
        'def render_html(page):\n    """Render an HTML page."""\n    return page\n\n'
        'def unrelated_task(value):\n    """Perform an unrelated task."""\n    return value\n',
        "search_fixture.py",
    )
    with tempfile.TemporaryDirectory() as directory:
        conn = get_connection(Path(directory) / "phase4.db")
        init_schema(conn)
        create_vec_symbols(conn, 3)
        file_id = upsert_file(conn, source.file_path, source.content_hash)
        parse_id = upsert_symbol(conn, file_id, source.symbols[0])
        render_id = upsert_symbol(conn, file_id, source.symbols[1])
        unrelated_id = upsert_symbol(conn, file_id, source.symbols[2])
        conn.execute("UPDATE symbols SET centrality_score = 1 WHERE id = ?", (parse_id,))
        conn.commit()
        upsert_embedding(conn, parse_id, [1.0, 0.0, 0.0])
        upsert_embedding(conn, render_id, [0.0, 1.0, 0.0])
        upsert_embedding(conn, unrelated_id, [0.0, 0.0, 1.0])
        nearest = vector_search(conn, [0.9, 0.1, 0.0], 2)
        check("vector search returns closest symbol first", nearest[0][0] == parse_id)
        mark_bm25_dirty(conn)
        bm25 = bm25_search(conn, "parse Python symbols", 2)
        check("BM25 returns relevant symbol", bm25 and bm25[0][0] == parse_id)
        check("BM25 clears dirty flag after rebuild", get_meta(conn, "bm25_dirty") == "0")
        with patch("src.search.hybrid.embed_text", return_value=[1.0, 0.0, 0.0]):
            results = hybrid_search(conn, "parse Python symbols", 2, "unused", "unused")
        check("hybrid search includes fused scores", results and "score" in results[0])
        check("hybrid search ranks parsing symbol first", results[0]["id"] == parse_id)
        conn.close()
    print("[OK] Phase 4 complete -- all checks passed.")


if __name__ == "__main__":
    main()

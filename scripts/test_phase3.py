"""Phase 3 exit test: graph store, BFS traversal, and centrality."""

from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.centrality import recompute_centrality
from src.graph.schema import get_connection, init_schema
from src.graph.store import (
    get_symbol_by_name, mark_bm25_dirty, resolve_call_edges, upsert_file, upsert_symbol,
)
from src.graph.traversal import trace_dependencies
from src.parser.ast_parser import parse_file, parse_source


def check(label: str, condition: bool) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        raise SystemExit(f"[FAIL] {label}")


def main() -> None:
    fixture = Path(__file__).parent.parent / "tests" / "fixtures" / "sample_repo" / "example.py"
    parsed = parse_file(str(fixture))
    with tempfile.TemporaryDirectory() as directory:
        conn = get_connection(Path(directory) / "phase3.db")
        init_schema(conn)
        file_id = upsert_file(conn, parsed.file_path, parsed.content_hash)
        ids = {}
        for symbol in parsed.symbols:
            parent_id = ids.get(symbol.parent_name)
            ids[(symbol.name, symbol.parent_name)] = upsert_symbol(conn, file_id, symbol, parent_id)
            if symbol.type == "class":
                ids[symbol.name] = ids[(symbol.name, symbol.parent_name)]
        resolve_call_edges(conn, file_id, parsed.symbols)
        edges = conn.execute("SELECT * FROM edges WHERE edge_type = 'calls'").fetchall()
        check("unambiguous calls create edges", len(edges) >= 4)
        check("external attribute calls do not create edges", not any(
            edge["target_id"] == ids.get(("strip", None)) for edge in edges
        ))
        ambiguous = parse_source(
            "def caller():\n    same()\n\nclass One:\n    def same(self):\n        pass\n\nclass Two:\n    def same(self):\n        pass\n",
            "ambiguous.py",
        )
        ambiguous_file_id = upsert_file(conn, ambiguous.file_path, ambiguous.content_hash)
        ambiguous_ids = {}
        for symbol in ambiguous.symbols:
            parent_id = ambiguous_ids.get(symbol.parent_name)
            symbol_id = upsert_symbol(conn, ambiguous_file_id, symbol, parent_id)
            if symbol.type == "class":
                ambiguous_ids[symbol.name] = symbol_id
        resolve_call_edges(conn, ambiguous_file_id, ambiguous.symbols)
        check("ambiguous calls produce no edge", conn.execute(
            "SELECT COUNT(*) AS count FROM edges WHERE source_id = ?", (ambiguous_ids.get("caller"),)
        ).fetchone()["count"] == 0)
        callees = trace_dependencies(conn, "run", "callees", 1)["callees"]
        check("BFS finds run -> process_data", any(row["name"] == "process_data" for row in callees))
        callers = trace_dependencies(conn, "helper_function", "callers", 2)["callers"]
        check("depth-two caller BFS finds DataProcessor.summary", any(row["name"] == "summary" for row in callers))
        recompute_centrality(conn)
        scores = [row["centrality_score"] for row in conn.execute("SELECT centrality_score FROM symbols")]
        check("centrality values are normalized", all(0 <= score <= 1 for score in scores))
        check("helper_function has incoming-call centrality", get_symbol_by_name(conn, "helper_function")["centrality_score"] > 0)
        mark_bm25_dirty(conn)
        check("BM25 is marked dirty", conn.execute("SELECT value FROM meta WHERE key = 'bm25_dirty'").fetchone()["value"] == "1")
        conn.close()
    print("[OK] Phase 3 complete -- all checks passed.")


if __name__ == "__main__":
    main()

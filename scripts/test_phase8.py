"""Phase 8 exit test: mocked end-to-end CLI indexing and MCP registration."""

import asyncio
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.cli import index_repository, reindex_embeddings
from src.graph.schema import create_vec_symbols
from src.server import create_server


def check(label: str, condition: bool) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        raise SystemExit(f"[FAIL] {label}")


def main() -> None:
    fixture = Path(__file__).parent.parent / "tests" / "fixtures" / "sample_repo"
    with tempfile.TemporaryDirectory() as directory:
        db_path = Path(directory) / "phase8.db"
        def initialize_vectors(conn, *_args):
            create_vec_symbols(conn, 3)
        with patch("src.cli.check_embedding_model", side_effect=initialize_vectors), patch("src.cli.embed_text", return_value=[0.1, 0.2, 0.3]), \
             patch("src.cli.generate_changelog_note", return_value="Indexed fixture."):
            result = index_repository(str(fixture), db_path)
        check("CLI index completes fixture pipeline", result["files_indexed"] == 2 and result["symbols_found"] >= 10)
        with patch("src.cli.probe_embedding_dim", return_value=3), patch("src.cli.embed_text", return_value=[0.1, 0.2, 0.3]):
            count = reindex_embeddings(str(fixture), db_path)
        check("embedding recovery does not reparse", count >= 10)
        with patch.dict(os.environ, {"DATABASE_PATH": str(db_path)}), patch("src.server.check_embedding_model"):
            server = create_server(str(fixture))
            tools = asyncio.run(server.list_tools())
            server._codebase_conn.close()
        check("server registers all seven named tools", {tool.name for tool in tools} == {
            "search_codebase", "get_file_context", "explain_function", "trace_dependencies",
            "detect_changes", "get_version_history", "get_codebase_health",
        })
    print("[OK] Phase 8 complete -- all checks passed.")


if __name__ == "__main__":
    main()

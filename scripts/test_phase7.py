"""Phase 7 exit test: direct schema checks for all MCP tool handlers."""

import asyncio
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.schema import get_connection, init_schema
from src.graph.store import insert_edge, upsert_file, upsert_symbol
from src.llm.file_summary import render_file_summary
from src.parser.ast_parser import parse_source
from src.tools.detect_changes import detect_changes
from src.tools.explain_function import explain_function
from src.tools.get_codebase_health import get_codebase_health
from src.tools.get_file_context import get_file_context
from src.tools.get_version_history import get_version_history
from src.tools.search_codebase import search_codebase
from src.tools.trace_dependencies import trace_dependencies
from src.versioning.version_store import record_diff, record_version


def check(label: str, condition: bool) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        raise SystemExit(f"[FAIL] {label}")


async def main() -> None:
    parsed = parse_source(
        'import os\n\ndef helper():\n    """Provide a useful value."""\n    return 1\n\n'
        'def caller():\n    """Call the helper."""\n    return helper()\n', "tool_fixture.py"
    )
    with tempfile.TemporaryDirectory() as directory:
        conn = get_connection(Path(directory) / "phase7.db")
        init_schema(conn)
        file_id = upsert_file(conn, parsed.file_path, parsed.content_hash)
        helper_id = upsert_symbol(conn, file_id, parsed.symbols[0])
        caller_id = upsert_symbol(conn, file_id, parsed.symbols[1])
        insert_edge(conn, caller_id, helper_id, "calls")
        conn.execute("UPDATE files SET file_summary = ? WHERE id = ?", (render_file_summary(parsed), file_id))
        conn.commit()
        helper = dict(conn.execute(
            "SELECT symbols.*, files.file_path FROM symbols JOIN files ON files.id = symbols.file_id WHERE symbols.id = ?",
            (helper_id,),
        ).fetchone())

        with patch("src.tools.search_codebase.hybrid_search", return_value=[{**helper, "score": 0.5}]):
            with patch("src.tools.search_codebase.get_or_generate_summary", return_value=("Generated helper summary.", False)) as generate:
                search = await search_codebase(conn, "useful helper")
        check("search_codebase returns tool schema", search[0]["symbol_id"] == helper_id and search[0]["score"] == 0.5 and generate.call_count == 1)
        context = await get_file_context(conn, parsed.file_path)
        check("get_file_context is zero-LLM and returns imports", context["imports"] == ["os"] and context["symbols"][0]["name"] == "helper")
        with patch("src.tools.explain_function.get_or_generate_summary", side_effect=[("Summary.", False), ("Summary.", True)]) as generate:
            first = await explain_function(conn, "helper")
            second = await explain_function(conn, "helper")
        check("explain_function uses summary cache contract", not first["cached"] and second["cached"] and generate.call_count == 2)
        check("explain_function returns fresh graph context", "caller" in first["architectural_context"])
        trace = await trace_dependencies(conn, "caller", "callees", 1)
        check("trace_dependencies returns callees", trace["callees"][0]["name"] == "helper")
        version_id = record_version(conn, "fixture-commit", "2026-01-01T00:00:00+00:00", "Added helper.")
        record_diff(conn, version_id, helper_id, "added")
        history = await get_version_history(conn, "helper")
        check("get_version_history returns version rows", history["history"][0]["commit_hash"] == "fixture-commit")
        health = await get_codebase_health(conn)
        check("get_codebase_health returns all metrics", set(health) == {"files_indexed", "symbols_tracked", "summaries_ready_percent", "tombstones_tracked", "renames_tracked"})
        changes = await detect_changes(conn, directory)
        check("detect_changes returns expected shape", set(changes) == {"from_version", "to_version", "added", "removed", "renamed", "modified"})
        conn.close()
    print("[OK] Phase 7 complete -- all checks passed.")


if __name__ == "__main__":
    asyncio.run(main())

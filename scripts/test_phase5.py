"""Phase 5 exit test: provider-independent summary, file-summary, and changelog logic."""

from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.schema import get_connection, get_meta, init_schema
from src.graph.store import upsert_file, upsert_symbol
from src.llm.changelog import generate_changelog_note
from src.llm.file_summary import render_file_summary
from src.llm.summarize import get_or_generate_summary
from src.parser.ast_parser import parse_source


def check(label: str, condition: bool) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        raise SystemExit(f"[FAIL] {label}")


def main() -> None:
    parsed = parse_source(
        'import os\n\ndef greet(name):\n    """Say hello to a person."""\n    return f"Hello {name}"\n',
        "greeting.py",
    )
    with tempfile.TemporaryDirectory() as directory:
        conn = get_connection(Path(directory) / "phase5.db")
        init_schema(conn)
        file_id = upsert_file(conn, parsed.file_path, parsed.content_hash)
        symbol_id = upsert_symbol(conn, file_id, parsed.symbols[0])
        symbol = dict(conn.execute("SELECT * FROM symbols WHERE id = ?", (symbol_id,)).fetchone())
        with patch("src.llm.summarize.local_generate", return_value="Greets a person.") as generate:
            summary, cached = get_or_generate_summary(conn, symbol, model="test", host="test")
            check("first summary invokes LLM", summary == "Greets a person." and not cached and generate.call_count == 1)
            summary, cached = get_or_generate_summary(conn, symbol, model="test", host="test")
            check("second summary uses content-hash cache", summary == "Greets a person." and cached and generate.call_count == 1)
        check("summary marks BM25 dirty", get_meta(conn, "bm25_dirty") == "1")
        rendered = render_file_summary(parsed)
        check("file summary is deterministic and includes imports", "Imports: os" in rendered and "greet (function)" in rendered)
        changes = [{"name": f"symbol_{index}", "centrality_score": index} for index in range(15)]
        with patch("src.llm.changelog.local_generate", return_value="Updated key symbols.") as generate:
            note = generate_changelog_note(conn, changes, [], [], [], "test", "test")
            prompt = generate.call_args.args[0]
            check("changelog is one provider call", note == "Updated key symbols." and generate.call_count == 1)
            check("changelog prompt is bounded", "... and 5 more changes" in prompt and "symbol_14" in prompt and "symbol_0" not in prompt)
        conn.close()
    print("[OK] Phase 5 complete -- all checks passed.")


if __name__ == "__main__":
    main()

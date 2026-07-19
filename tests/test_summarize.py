from pathlib import Path
from unittest.mock import patch

from src.graph.schema import get_connection, init_schema
from src.graph.store import upsert_file, upsert_symbol
from src.llm.summarize import _format_structured_summary, get_or_generate_summary
from src.parser.ast_parser import parse_file


def test_lazy_summary_prompt_includes_source_and_requires_specifics(tmp_path):
    source_path = Path(__file__).parents[1] / "src" / "search" / "keyword_search.py"
    parsed = parse_file(str(source_path))
    target = next(symbol for symbol in parsed.symbols if symbol.name == "get_corpus_texts")
    conn = get_connection(tmp_path / "summary.db")
    try:
        init_schema(conn)
        file_id = upsert_file(conn, parsed.file_path, parsed.content_hash)
        symbol_id = upsert_symbol(conn, file_id, target)
        symbol = dict(conn.execute("SELECT * FROM symbols WHERE id = ?", (symbol_id,)).fetchone())
        with patch("src.llm.summarize.local_generate", return_value='{"purpose":"Purpose.","mechanics":"Mechanics.","returns":"Returns."}') as generate:
            summary, cached = get_or_generate_summary(conn, symbol, model="test", host="test")
        prompt = generate.call_args.args[0]
        assert summary == "Purpose: Purpose.\nMechanics: Mechanics.\nReturns: Returns."
        assert cached is False
        assert "SELECT symbols.id" in prompt
        assert "summary_cache" in prompt
        assert "Respond ONLY with a JSON object" in prompt
        assert "Accurately distinguish SQL rows" in prompt
    finally:
        conn.close()


def test_structured_summary_falls_back_when_provider_returns_invalid_json():
    assert _format_structured_summary("usable plain-text response") == "usable plain-text response"

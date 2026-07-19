from pathlib import Path

from src.parser.ast_parser import parse_file, parse_source


FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo" / "example.py"


def test_parser_extracts_symbols_docs_imports_and_calls():
    parsed = parse_file(str(FIXTURE))
    symbols = {symbol.name: symbol for symbol in parsed.symbols}

    assert {"helper_function", "process_data", "DataProcessor", "run"} <= symbols.keys()
    assert symbols["DataProcessor"].type == "class"
    assert symbols["run"].parent_name == "DataProcessor"
    assert "Add two numbers" in symbols["helper_function"].raw_docstring
    assert {"os", "sys", "pathlib"} <= set(parsed.imports)
    assert "helper_function" in symbols["process_data"].called_names
    assert len(parsed.content_hash) == len(symbols["run"].content_hash) == 64


def test_parse_source_handles_a_simple_function():
    parsed = parse_source('def greet(name):\n    """Say hello."""\n    return name\n')
    assert parsed.symbols[0].name == "greet"
    assert parsed.symbols[0].start_line == 1

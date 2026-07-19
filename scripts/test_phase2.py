"""
Phase 2 exit test -- tree-sitter parser.

Usage:
    python -m uv run python scripts/test_phase2.py

Verifies:
- Symbol extraction (names, types, line ranges)
- Docstring extraction (present and absent)
- Import extraction
- Called-names extraction
- Content hashing
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.parser.ast_parser import parse_file, parse_source


def check(label: str, condition: bool):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}")
    if not condition:
        raise SystemExit(f"\n[FAIL] Phase 2 failed at: {label}")


def main():
    print("\n=== Phase 2 Exit Test: Tree-sitter Parser ===\n")

    # ---- Test with fixture file ----
    fixture_path = str(
        __import__("pathlib").Path(__file__).parent.parent
        / "tests" / "fixtures" / "sample_repo" / "example.py"
    )

    print("1. Parse fixture file")
    result = parse_file(fixture_path)
    check("ParsedFile returned", result is not None)
    check("file_path is set", result.file_path.endswith("example.py"))
    check("content_hash is a hex string", len(result.content_hash) == 64)
    check("raw_content is non-empty", len(result.raw_content) > 0)

    # ---- Symbols ----
    print("\n2. Symbol extraction")
    sym_names = [s.name for s in result.symbols]
    print(f"   Found symbols: {sym_names}")

    check("helper_function found", "helper_function" in sym_names)
    check("process_data found", "process_data" in sym_names)
    check("no_docstring_func found", "no_docstring_func" in sym_names)
    check("DataProcessor class found", "DataProcessor" in sym_names)
    check("__init__ method found", "__init__" in sym_names)
    check("add_item method found", "add_item" in sym_names)
    check("run method found", "run" in sym_names)
    check("summary method found", "summary" in sym_names)

    # ---- Types ----
    print("\n3. Symbol types")
    type_map = {s.name: s.type for s in result.symbols}
    check("helper_function is 'function'", type_map.get("helper_function") == "function")
    check("DataProcessor is 'class'", type_map.get("DataProcessor") == "class")
    check("__init__ is 'method'", type_map.get("__init__") == "method")
    check("run is 'method'", type_map.get("run") == "method")

    # ---- Line ranges ----
    print("\n4. Line ranges")
    helper = next(s for s in result.symbols if s.name == "helper_function")
    check("helper_function has valid start_line", helper.start_line > 0)
    check("helper_function end_line >= start_line", helper.end_line >= helper.start_line)

    # ---- Parent names (methods) ----
    print("\n5. Parent names")
    init_sym = next(s for s in result.symbols if s.name == "__init__")
    check("__init__ parent is DataProcessor", init_sym.parent_name == "DataProcessor")
    check("helper_function parent is None", helper.parent_name is None)

    # ---- Signatures ----
    print("\n6. Signatures")
    check(
        "helper_function signature starts with 'def'",
        helper.signature.startswith("def helper_function"),
    )
    dp = next(s for s in result.symbols if s.name == "DataProcessor")
    check(
        "DataProcessor signature starts with 'class'",
        dp.signature.startswith("class DataProcessor"),
    )

    # ---- Docstrings ----
    print("\n7. Docstrings")
    check("helper_function has docstring", helper.raw_docstring is not None)
    check(
        "helper_function docstring content",
        "Add two numbers" in helper.raw_docstring,
    )
    no_doc = next(s for s in result.symbols if s.name == "no_docstring_func")
    check("no_docstring_func has no docstring", no_doc.raw_docstring is None)
    check("DataProcessor has docstring", dp.raw_docstring is not None)

    # ---- Content hashes ----
    print("\n8. Content hashes")
    check("helper_function has content_hash", len(helper.content_hash) == 64)
    check(
        "Different functions have different hashes",
        helper.content_hash != no_doc.content_hash,
    )

    # ---- Imports ----
    print("\n9. Imports")
    print(f"   Found imports: {result.imports}")
    check("'os' imported", "os" in result.imports)
    check("'sys' imported", "sys" in result.imports)
    check("'pathlib' imported", "pathlib" in result.imports)

    # ---- Called names ----
    print("\n10. Called names")
    process_sym = next(s for s in result.symbols if s.name == "process_data")
    print(f"   process_data calls: {process_sym.called_names}")
    check(
        "process_data calls helper_function",
        "helper_function" in process_sym.called_names,
    )
    check(
        "process_data calls strip (attribute call)",
        "strip" in process_sym.called_names,
    )

    run_sym = next(s for s in result.symbols if s.name == "run")
    print(f"   run() calls: {run_sym.called_names}")
    check(
        "run() calls process_data",
        "process_data" in run_sym.called_names,
    )

    # ---- parse_source convenience ----
    print("\n11. parse_source (from string)")
    src = 'def greet(name: str) -> str:\n    """Say hello."""\n    return f"Hi {name}"\n'
    ps = parse_source(src, file_path="test.py")
    check("parse_source returns ParsedFile", ps is not None)
    check("parse_source extracts 1 symbol", len(ps.symbols) == 1)
    check("Symbol name is 'greet'", ps.symbols[0].name == "greet")

    # ---- Second fixture file ----
    print("\n12. Second fixture file (utils.py)")
    utils_path = str(
        __import__("pathlib").Path(__file__).parent.parent
        / "tests" / "fixtures" / "sample_repo" / "utils.py"
    )
    utils_result = parse_file(utils_path)
    util_names = [s.name for s in utils_result.symbols]
    print(f"   Found symbols: {util_names}")
    check("count_items found", "count_items" in util_names)
    check("format_output found", "format_output" in util_names)
    check("'collections' imported", "collections" in utils_result.imports)

    print("\n[OK] Phase 2 complete -- all checks passed.\n")


if __name__ == "__main__":
    main()

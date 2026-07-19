"""Deterministic, zero-LLM file summaries."""

from __future__ import annotations

from src.parser.ast_parser import ParsedFile


def render_file_summary(parsed_file: ParsedFile) -> str:
    """Render imports and symbol docstrings from parser output without an LLM call."""
    imports = ", ".join(parsed_file.imports) if parsed_file.imports else "none"
    lines = [f"File: {parsed_file.file_path}", f"Imports: {imports}", "", "Symbols:"]
    for symbol in parsed_file.symbols:
        docstring = (symbol.raw_docstring or "no docstring").splitlines()[0].strip()
        lines.append(f"  - {symbol.name} ({symbol.type}): {docstring}")
    return "\n".join(lines)

"""
src/parser/ast_parser.py

Tree-sitter-based Python parser for the Codebase Intelligence MCP Server.

Extracts:
- Functions, classes, and methods with line ranges
- Signatures, docstrings, content hashes
- Import statements
- Raw called names (for call-edge resolution in graph/store.py)

Uses tree-sitter v0.26+ API: Language(tree_sitter_python.language()) + Parser(lang).
"""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import tree_sitter_python as tsp
from tree_sitter import Language, Parser


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ParsedSymbol:
    """One function, class, or method extracted from a Python file."""
    name: str
    type: str                          # 'function' | 'class' | 'method'
    start_line: int                    # 1-indexed
    end_line: int                      # 1-indexed
    signature: str                     # def/class line text
    raw_docstring: str | None
    content_hash: str                  # SHA-256 of the symbol's source text
    parent_name: str | None            # for methods: the enclosing class name
    called_names: list[str] = field(default_factory=list)


@dataclass
class ParsedFile:
    """Parsed result for one .py file."""
    file_path: str
    content_hash: str                  # SHA-256 of the entire file content
    symbols: list[ParsedSymbol]
    imports: list[str]                 # module names imported
    raw_content: str


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def compute_hash(text: str) -> str:
    """Return the SHA-256 hex digest of a string."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


# ---------------------------------------------------------------------------
# Parser singleton
# ---------------------------------------------------------------------------

_LANGUAGE = Language(tsp.language())
_PARSER = Parser(_LANGUAGE)


# ---------------------------------------------------------------------------
# Node helpers
# ---------------------------------------------------------------------------

def _node_text(node, source_bytes: bytes) -> str:
    """Extract the source text for a tree-sitter node."""
    return source_bytes[node.start_byte:node.end_byte].decode(
        "utf-8", errors="replace"
    )


def _extract_docstring(body_node, source_bytes: bytes) -> str | None:
    """
    Extract the docstring from a function/class body.
    A docstring is the first child of the body that is an
    expression_statement containing a single string node.
    """
    if body_node is None:
        return None

    for child in body_node.children:
        # Skip whitespace / comments
        if child.type in ("comment", "newline"):
            continue
        if child.type == "expression_statement":
            for sub in child.children:
                if sub.type == "string":
                    raw = _node_text(sub, source_bytes)
                    # Strip surrounding quotes (""", ''', ", ')
                    for q in ('"""', "'''", '"', "'"):
                        if raw.startswith(q) and raw.endswith(q):
                            return raw[len(q):-len(q)].strip()
                    return raw.strip()
        # First non-comment, non-docstring statement → no docstring
        break
    return None


def _extract_signature(node, source_bytes: bytes) -> str:
    """
    Extract the signature line of a function or class definition.
    This is everything from 'def'/'class' up to (and including) the colon.
    """
    text = _node_text(node, source_bytes)
    # Take the first line (which contains `def name(...):` or `class Name...:`)
    first_line = text.split("\n")[0].rstrip()
    return first_line


def _extract_called_names(node, source_bytes: bytes) -> list[str]:
    """
    Walk a node's subtree and extract raw function/method call names.

    For `foo()` → extracts "foo"
    For `obj.method()` → extracts "method" (the attribute name)
    For `module.sub.func()` → extracts "func"

    This is the raw extraction step. Resolution to actual symbols (§8.2
    heuristic) happens in graph/store.py.
    """
    names = []
    _walk_for_calls(node, source_bytes, names)
    return names


def _walk_for_calls(node, source_bytes: bytes, names: list[str]):
    """Recursively walk the tree to find call nodes."""
    if node.type == "call":
        func_node = node.child_by_field_name("function")
        if func_node is not None:
            if func_node.type == "identifier":
                # Simple call: foo()
                names.append(_node_text(func_node, source_bytes))
            elif func_node.type == "attribute":
                # Attribute call: obj.method()
                attr = func_node.child_by_field_name("attribute")
                if attr is not None:
                    names.append(_node_text(attr, source_bytes))

    for child in node.children:
        _walk_for_calls(child, source_bytes, names)


def _extract_imports(root_node, source_bytes: bytes) -> list[str]:
    """
    Extract module names from top-level import statements.

    `import foo` → "foo"
    `import foo.bar` → "foo.bar"
    `from foo import bar` → "foo"
    `from foo.bar import baz` → "foo.bar"
    """
    imports = []
    for child in root_node.children:
        if child.type == "import_statement":
            # import foo, bar
            for sub in child.children:
                if sub.type == "dotted_name":
                    imports.append(_node_text(sub, source_bytes))
                elif sub.type == "aliased_import":
                    name_node = sub.child_by_field_name("name")
                    if name_node:
                        imports.append(_node_text(name_node, source_bytes))
        elif child.type == "import_from_statement":
            # from foo.bar import baz
            module_node = child.child_by_field_name("module_name")
            if module_node:
                imports.append(_node_text(module_node, source_bytes))
    return imports


# ---------------------------------------------------------------------------
# Symbol extraction
# ---------------------------------------------------------------------------

def _extract_symbols_from_class(
    class_node, source_bytes: bytes, class_name: str
) -> list[ParsedSymbol]:
    """Extract methods from a class definition node."""
    methods = []
    body = class_node.child_by_field_name("body")
    if body is None:
        return methods

    for child in body.children:
        if child.type == "function_definition":
            name_node = child.child_by_field_name("name")
            if name_node is None:
                continue
            method_name = _node_text(name_node, source_bytes)
            method_body = child.child_by_field_name("body")
            method_source = _node_text(child, source_bytes)

            methods.append(ParsedSymbol(
                name=method_name,
                type="method",
                start_line=child.start_point[0] + 1,  # 0-indexed → 1-indexed
                end_line=child.end_point[0] + 1,
                signature=_extract_signature(child, source_bytes),
                raw_docstring=_extract_docstring(method_body, source_bytes),
                content_hash=compute_hash(method_source),
                parent_name=class_name,
                called_names=_extract_called_names(child, source_bytes),
            ))
    return methods


def _extract_symbols(root_node, source_bytes: bytes) -> list[ParsedSymbol]:
    """
    Extract all top-level functions, classes, and their methods
    from the root node of a parsed Python file.
    """
    symbols = []

    for child in root_node.children:
        if child.type == "function_definition":
            name_node = child.child_by_field_name("name")
            if name_node is None:
                continue
            func_name = _node_text(name_node, source_bytes)
            func_body = child.child_by_field_name("body")
            func_source = _node_text(child, source_bytes)

            symbols.append(ParsedSymbol(
                name=func_name,
                type="function",
                start_line=child.start_point[0] + 1,
                end_line=child.end_point[0] + 1,
                signature=_extract_signature(child, source_bytes),
                raw_docstring=_extract_docstring(func_body, source_bytes),
                content_hash=compute_hash(func_source),
                parent_name=None,
                called_names=_extract_called_names(child, source_bytes),
            ))

        elif child.type == "class_definition":
            name_node = child.child_by_field_name("name")
            if name_node is None:
                continue
            class_name = _node_text(name_node, source_bytes)
            class_body = child.child_by_field_name("body")
            class_source = _node_text(child, source_bytes)

            symbols.append(ParsedSymbol(
                name=class_name,
                type="class",
                start_line=child.start_point[0] + 1,
                end_line=child.end_point[0] + 1,
                signature=_extract_signature(child, source_bytes),
                raw_docstring=_extract_docstring(class_body, source_bytes),
                content_hash=compute_hash(class_source),
                parent_name=None,
                called_names=[],  # calls inside classes are tracked per-method
            ))

            # Extract methods from the class body
            methods = _extract_symbols_from_class(child, source_bytes, class_name)
            symbols.extend(methods)

        elif child.type == "decorated_definition":
            # Handle decorated functions and classes
            for sub in child.children:
                if sub.type == "function_definition":
                    name_node = sub.child_by_field_name("name")
                    if name_node is None:
                        continue
                    func_name = _node_text(name_node, source_bytes)
                    func_body = sub.child_by_field_name("body")
                    # Include decorators in the source for hashing
                    full_source = _node_text(child, source_bytes)

                    symbols.append(ParsedSymbol(
                        name=func_name,
                        type="function",
                        start_line=child.start_point[0] + 1,
                        end_line=child.end_point[0] + 1,
                        signature=_extract_signature(sub, source_bytes),
                        raw_docstring=_extract_docstring(func_body, source_bytes),
                        content_hash=compute_hash(full_source),
                        parent_name=None,
                        called_names=_extract_called_names(sub, source_bytes),
                    ))

                elif sub.type == "class_definition":
                    name_node = sub.child_by_field_name("name")
                    if name_node is None:
                        continue
                    class_name = _node_text(name_node, source_bytes)
                    class_body = sub.child_by_field_name("body")
                    full_source = _node_text(child, source_bytes)

                    symbols.append(ParsedSymbol(
                        name=class_name,
                        type="class",
                        start_line=child.start_point[0] + 1,
                        end_line=child.end_point[0] + 1,
                        signature=_extract_signature(sub, source_bytes),
                        raw_docstring=_extract_docstring(class_body, source_bytes),
                        content_hash=compute_hash(full_source),
                        parent_name=None,
                        called_names=[],
                    ))

                    methods = _extract_symbols_from_class(
                        sub, source_bytes, class_name
                    )
                    symbols.extend(methods)

    return symbols


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_file(file_path: str) -> ParsedFile:
    """
    Parse a single .py file and return its structured representation.

    Returns a ParsedFile with:
    - All functions, classes, and methods as ParsedSymbol objects
    - Module-level imports
    - Content hash for the whole file
    """
    path = Path(file_path)
    raw_content = path.read_text(encoding="utf-8", errors="replace")
    source_bytes = raw_content.encode("utf-8", errors="replace")

    tree = _PARSER.parse(source_bytes)
    root = tree.root_node

    symbols = _extract_symbols(root, source_bytes)
    imports = _extract_imports(root, source_bytes)

    return ParsedFile(
        file_path=str(path),
        content_hash=compute_hash(raw_content),
        symbols=symbols,
        imports=imports,
        raw_content=raw_content,
    )


def parse_source(source: str, file_path: str = "<string>") -> ParsedFile:
    """
    Parse Python source code from a string (useful for testing).
    """
    source_bytes = source.encode("utf-8", errors="replace")
    tree = _PARSER.parse(source_bytes)
    root = tree.root_node

    symbols = _extract_symbols(root, source_bytes)
    imports = _extract_imports(root, source_bytes)

    return ParsedFile(
        file_path=file_path,
        content_hash=compute_hash(source),
        symbols=symbols,
        imports=imports,
        raw_content=source,
    )

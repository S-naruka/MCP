"""stdio MCP server registration for the seven Codebase Intelligence tools."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from src.graph.schema import get_connection, get_db_path, init_schema
from src.search.embeddings import check_embedding_model
from src.tools.detect_changes import detect_changes
from src.tools.explain_function import explain_function
from src.tools.get_codebase_health import get_codebase_health
from src.tools.get_file_context import get_file_context
from src.tools.get_version_history import get_version_history
from src.tools.search_codebase import search_codebase
from src.tools.trace_dependencies import trace_dependencies


def create_server(repo_path: str | None = None) -> FastMCP:
    """Create a configured server; model compatibility is checked before serving."""
    load_dotenv()
    repo_path = repo_path or os.environ.get("REPO_PATH")
    if not repo_path:
        raise RuntimeError("REPO_PATH must be set before starting the MCP server.")
    conn = get_connection(get_db_path(str(Path(repo_path).resolve())))
    init_schema(conn)
    check_embedding_model(
        conn,
        os.environ.get("EMBEDDING_MODEL", "qwen3-embedding:0.6b"),
        os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
    )
    mcp = FastMCP("Codebase Intelligence")
    # Retained for the server lifetime; tests and embedding hosts can close it
    # explicitly when they construct a server without starting stdio transport.
    setattr(mcp, "_codebase_conn", conn)

    @mcp.tool(name="search_codebase")
    async def search_codebase_tool(query: str, top_k: int = 5) -> list[dict]:
        """Search indexed code by hybrid semantic and keyword relevance."""
        return await search_codebase(conn, query, top_k)

    @mcp.tool(name="get_file_context")
    async def get_file_context_tool(file_path: str) -> dict:
        """Get instant no-LLM context for an indexed file."""
        return await get_file_context(conn, file_path)

    @mcp.tool(name="explain_function")
    async def explain_function_tool(symbol_name: str, force_refresh: bool = False) -> dict:
        """Explain a symbol with a lazy cached summary and fresh graph context."""
        return await explain_function(conn, symbol_name, force_refresh)

    @mcp.tool(name="trace_dependencies")
    async def trace_dependencies_tool(symbol_name: str, direction: str = "both", depth: int = 1,
                                      include_tombstones: bool = False) -> dict:
        """Trace callers and callees through the indexed call graph."""
        return await trace_dependencies(conn, symbol_name, direction, depth, include_tombstones)

    @mcp.tool(name="detect_changes")
    async def detect_changes_tool(since_version: str = "last") -> dict:
        """Detect and record source changes since an indexed version."""
        return await detect_changes(conn, repo_path, since_version)

    @mcp.tool(name="get_version_history")
    async def get_version_history_tool(symbol_name: str) -> dict:
        """Retrieve recorded changes for a symbol and its rename lineage."""
        return await get_version_history(conn, symbol_name)

    @mcp.tool(name="get_codebase_health")
    async def get_codebase_health_tool() -> dict:
        """Return index and organic-summary coverage metrics."""
        return await get_codebase_health(conn)

    return mcp


load_dotenv()
# MCP Inspector discovers servers by importing this standard module-level name.
# With REPO_PATH configured, this is the fully registered live server; retaining
# an unconfigured placeholder keeps imports and helpful direct-run errors safe.
mcp = (
    create_server(os.environ["REPO_PATH"])
    if os.environ.get("REPO_PATH")
    else FastMCP("Codebase Intelligence (configure REPO_PATH)")
)


def main() -> None:
    if not os.environ.get("REPO_PATH"):
        raise RuntimeError("REPO_PATH must be set before starting the MCP server.")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

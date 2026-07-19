# Architecture

```mermaid
flowchart LR
    P[Tree-sitter parser] --> G[Graph Store]
    G --> DB[(SQLite + WAL)]
    G --> C[In-degree centrality]
    E[Ollama embeddings] --> V[(sqlite-vec: vec_symbols)]
    G --> B[BM25 in memory]
    DB --> B
    MCP[FastMCP stdio server] --> T[Seven MCP tools]
    T --> G
    T --> S[Hybrid search]
    S --> V
    S --> B
    T --> L[Lazy summaries]
    L --> Cache[(summary_cache)]
    Git[Git commits] --> Versioning
    Versioning --> DB
```

Indexing is synchronous: Python files are parsed, persisted, embedded, rendered into deterministic file summaries, and then centrality is recomputed. BM25 is rebuilt only on the next search after `bm25_dirty` is set.

LLM summaries are generated only on demand. The cached text is keyed by the symbol’s own content hash; caller and callee context is read live from the graph so it never becomes stale in a cached summary.

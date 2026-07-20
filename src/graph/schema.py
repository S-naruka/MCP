"""
src/graph/schema.py

SQLite schema management for the Codebase Intelligence MCP Server.

Responsibilities:
- Derive the database file path from the repo path (or DATABASE_PATH env override).
- Open a connection with sqlite-vec loaded, WAL mode, and busy_timeout set.
- Create all non-vector tables (init_schema).
- Create the vec_symbols virtual table at a runtime-detected dimension (create_vec_symbols).
- Provide meta key/value helpers.
"""

import hashlib
import os
import re
import sqlite3
import sqlite_vec
from pathlib import Path
from datetime import datetime, timezone


# ---------------------------------------------------------------------------
# Database path resolution
# ---------------------------------------------------------------------------

def _slugify(repo_path: str) -> str:
    """Convert a repo path to a readable, path-unique filename slug."""
    resolved = Path(repo_path).resolve()
    name = resolved.name or "repo"
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", name).strip("_")
    digest = hashlib.sha256(os.path.normcase(str(resolved)).encode("utf-8")).hexdigest()[:12]
    return f"{slug or 'repo'}-{digest}"


def get_db_path(repo_path: str) -> Path:
    """
    Return the SQLite database file path for a given repo.

    Priority:
    1. DATABASE_PATH environment variable (if set and non-empty)
    2. ~/.codebase-intel/<repo-slug>.db
    """
    env_path = os.environ.get("DATABASE_PATH", "").strip()
    if env_path:
        return Path(env_path).expanduser().resolve()

    base_dir = Path.home() / ".codebase-intel"
    base_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(repo_path)
    return base_dir / f"{slug}.db"


# ---------------------------------------------------------------------------
# Connection factory
# ---------------------------------------------------------------------------

def get_connection(db_path: Path) -> sqlite3.Connection:
    """
    Open a SQLite connection with:
    - sqlite-vec extension loaded (enables vec0 virtual tables)
    - WAL journal mode (readers don't block writers)
    - busy_timeout = 5000 ms (absorbs brief write collisions)
    - Row factory set to sqlite3.Row for dict-like access

    Note on concurrency (§8.6): WAL + busy_timeout is the entire concurrency
    story for v1.3. This is sufficient for a local single-user tool but is NOT
    safe under heavy simultaneous multi-process writes.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row

    # Load the sqlite-vec extension (provides vec0 virtual table support)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    # WAL mode: allows readers and one writer to proceed concurrently
    conn.execute("PRAGMA journal_mode = WAL")
    # Busy timeout: wait up to 5 seconds before raising OperationalError on lock
    conn.execute("PRAGMA busy_timeout = 5000")
    # Enable foreign key enforcement
    conn.execute("PRAGMA foreign_keys = ON")

    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Schema: non-vector tables
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
    -- Rows used: embedding_model, embedding_dim, bm25_dirty
);

CREATE TABLE IF NOT EXISTS files (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path    TEXT UNIQUE NOT NULL,
    content_hash TEXT NOT NULL,
    file_summary TEXT,        -- instant template summary, no LLM (§7)
    last_updated TEXT         -- ISO-8601 timestamp
);

CREATE TABLE IF NOT EXISTS symbols (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id          INTEGER NOT NULL,
    name             TEXT NOT NULL,
    type             TEXT NOT NULL,         -- 'function' | 'class' | 'method'
    start_line       INTEGER NOT NULL,
    end_line         INTEGER NOT NULL,
    signature        TEXT,
    raw_docstring    TEXT,
    content_hash     TEXT NOT NULL,
    parent_id        INTEGER,               -- for methods: the containing class's symbol id
    has_summary      BOOLEAN DEFAULT 0,     -- 1 once an LLM summary is cached
    status           TEXT DEFAULT 'active', -- 'active' | 'removed' (tombstoned)
    centrality_score REAL DEFAULT 0,        -- normalized in-degree count (§8.7)
    renamed_from_id  INTEGER,               -- points to the prior symbol id on rename
    FOREIGN KEY (file_id)        REFERENCES files(id),
    FOREIGN KEY (parent_id)      REFERENCES symbols(id),
    FOREIGN KEY (renamed_from_id) REFERENCES symbols(id)
);

CREATE TABLE IF NOT EXISTS edges (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id    INTEGER NOT NULL,
    target_id    INTEGER NOT NULL,
    edge_type    TEXT NOT NULL,         -- 'calls' | 'imports' | 'inherits'
    is_historical BOOLEAN DEFAULT 0,   -- 1 when source or target is tombstoned
    FOREIGN KEY (source_id) REFERENCES symbols(id),
    FOREIGN KEY (target_id) REFERENCES symbols(id)
);

CREATE TABLE IF NOT EXISTS versions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    commit_hash    TEXT NOT NULL,
    timestamp      TEXT NOT NULL,       -- ISO-8601
    changelog_note TEXT                 -- one bounded LLM sentence (§8.4)
);

CREATE TABLE IF NOT EXISTS version_diffs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id  INTEGER NOT NULL,
    symbol_id   INTEGER,                -- NULL for file-level diffs
    change_type TEXT NOT NULL,          -- 'added' | 'removed' | 'renamed' | 'modified'
    detail      TEXT,                   -- e.g. rename target name
    FOREIGN KEY (version_id) REFERENCES versions(id),
    FOREIGN KEY (symbol_id)  REFERENCES symbols(id)
);

CREATE TABLE IF NOT EXISTS summary_cache (
    content_hash TEXT PRIMARY KEY,
    summary      TEXT NOT NULL,
    model_used   TEXT,
    created_at   TEXT                   -- ISO-8601
);

-- Indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_symbols_file_id   ON symbols(file_id);
CREATE INDEX IF NOT EXISTS idx_symbols_name      ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_status    ON symbols(status);
CREATE INDEX IF NOT EXISTS idx_edges_source      ON edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target      ON edges(target_id);
CREATE INDEX IF NOT EXISTS idx_version_diffs_sym ON version_diffs(symbol_id);
"""


def init_schema(conn: sqlite3.Connection) -> None:
    """
    Create all non-vector tables and indexes if they don't already exist.

    vec_symbols is NOT created here because its dimension must be detected
    at runtime from the embedding model (§8.10). Call create_vec_symbols()
    separately after probing the embedding dimension.
    """
    conn.executescript(_SCHEMA_SQL)
    conn.commit()


# ---------------------------------------------------------------------------
# vec_symbols: dynamic dimension (§8.10)
# ---------------------------------------------------------------------------

def create_vec_symbols(conn: sqlite3.Connection, dim: int) -> None:
    """
    Create the vec_symbols virtual table at the given embedding dimension.

    This must be called AFTER init_schema and AFTER the embedding dimension
    has been detected from the actual model (§8.10).

    If the table already exists at the correct dimension, this is a no-op.
    If the table exists at a DIFFERENT dimension, the caller (embeddings.py)
    is responsible for dropping it first via drop_vec_symbols().
    """
    conn.execute(f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS vec_symbols USING vec0(
            symbol_id INTEGER PRIMARY KEY,
            embedding FLOAT[{dim}]
        )
    """)
    conn.commit()


def drop_vec_symbols(conn: sqlite3.Connection) -> None:
    """
    Drop the vec_symbols virtual table.
    Called during 'codebase-intel reindex-embeddings' recovery (§8.10).
    """
    conn.execute("DROP TABLE IF EXISTS vec_symbols")
    conn.commit()


# ---------------------------------------------------------------------------
# Meta key/value helpers
# ---------------------------------------------------------------------------

def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    """Retrieve a value from the meta table. Returns None if key not found."""
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def set_meta(conn: sqlite3.Connection, key: str, value: str, *, commit: bool = True) -> None:
    """Insert or update a key in the meta table."""
    conn.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    if commit:
        conn.commit()


# ---------------------------------------------------------------------------
# Utility: current UTC timestamp
# ---------------------------------------------------------------------------

def utc_now() -> str:
    """Return current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()

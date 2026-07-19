"""
Phase 1 exit test — run this after installing Python 3.11+ and uv.

Usage:
    uv run python scripts/test_phase1.py

Expected output: all checks printed as PASS.
"""

import sys
import sqlite3

# Ensure we can import from src/
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.graph.schema import (
    get_db_path,
    get_connection,
    init_schema,
    create_vec_symbols,
    drop_vec_symbols,
    get_meta,
    set_meta,
)


def check(label: str, condition: bool):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}")
    if not condition:
        raise SystemExit(f"\n[FAIL] Phase 1 failed at: {label}")


def main():
    print("\n=== Phase 1 Exit Test: Project Scaffold & Schema ===\n")

    # ── 1. DB path resolution ─────────────────────────────────────────────
    print("1. DB path resolution")
    path = get_db_path("/some/test/repo")
    check("get_db_path returns a Path object", hasattr(path, "suffix"))
    check("DB path ends in .db", str(path).endswith(".db"))
    check("DB path slug contains 'repo'", "repo" in path.name)

    # ── 2. Connection: extension + WAL ────────────────────────────────────
    print("\n2. Connection factory")
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        db_path = __import__("pathlib").Path(tmp) / "test_phase1.db"
        conn = get_connection(db_path)
        check("Connection opens without error", conn is not None)

        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        check(f"WAL mode active (got: {journal})", journal == "wal")

        busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        check(f"busy_timeout = 5000 (got: {busy})", busy == 5000)

        # ── 3. Schema creation ────────────────────────────────────────────
        print("\n3. Schema creation (non-vector tables)")
        init_schema(conn)

        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        for expected in ["meta", "files", "symbols", "edges", "versions", "version_diffs", "summary_cache"]:
            check(f"Table '{expected}' exists", expected in tables)

        check("vec_symbols NOT yet created (correct)", "vec_symbols" not in tables)

        # ── 4. vec_symbols dynamic creation ──────────────────────────────
        print("\n4. vec_symbols dynamic creation")
        create_vec_symbols(conn, dim=128)
        tables2 = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        check("vec_symbols created at dim=128", "vec_symbols" in tables2)

        # ── 5. drop and recreate at different dim (reindex-embeddings) ────
        print("\n5. Drop + recreate vec_symbols (reindex-embeddings simulation)")
        drop_vec_symbols(conn)
        tables3 = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        check("vec_symbols dropped", "vec_symbols" not in tables3)
        create_vec_symbols(conn, dim=768)
        tables4 = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        check("vec_symbols recreated at dim=768", "vec_symbols" in tables4)

        # ── 6. Meta helpers ───────────────────────────────────────────────
        print("\n6. Meta key/value helpers")
        check("get_meta returns None for missing key", get_meta(conn, "nonexistent") is None)
        set_meta(conn, "test_key", "hello")
        check("set_meta + get_meta round-trip", get_meta(conn, "test_key") == "hello")
        set_meta(conn, "test_key", "updated")
        check("set_meta updates existing key", get_meta(conn, "test_key") == "updated")

        conn.close()

    print("\n[OK] Phase 1 complete -- all checks passed.\n")


if __name__ == "__main__":
    main()

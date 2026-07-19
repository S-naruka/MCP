"""Phase 6 exit test: version rows, tombstones, and exact-hash rename relinking."""

from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph.schema import get_connection, init_schema
from src.graph.store import insert_edge, upsert_file, upsert_symbol
from src.versioning.git_diff import is_git_repo
from src.versioning.tombstone import process_version_changes
from src.versioning.version_store import get_last_version, record_version


def check(label: str, condition: bool) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        raise SystemExit(f"[FAIL] {label}")


def symbol(name: str, content_hash: str) -> dict:
    return {"name": name, "type": "function", "start_line": 1, "end_line": 2,
            "signature": f"def {name}():", "raw_docstring": None, "content_hash": content_hash}


def row(conn, symbol_id: int) -> dict:
    return dict(conn.execute("SELECT * FROM symbols WHERE id = ?", (symbol_id,)).fetchone())


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        conn = get_connection(Path(directory) / "phase6.db")
        init_schema(conn)
        file_id = upsert_file(conn, "example.py", "file-v1")
        old_id = upsert_symbol(conn, file_id, symbol("old_name", "same-body"))
        gone_id = upsert_symbol(conn, file_id, symbol("gone", "gone-body"))
        modified_id = upsert_symbol(conn, file_id, symbol("modified", "old-content"))
        insert_edge(conn, old_id, modified_id, "calls")
        old_symbols = [row(conn, old_id), row(conn, gone_id), row(conn, modified_id)]
        version_id = record_version(conn, "abc123", "2026-01-01T00:00:00+00:00")
        renamed_id = upsert_symbol(conn, file_id, symbol("new_name", "same-body"))
        upsert_symbol(conn, file_id, symbol("modified", "new-content"))
        added_id = upsert_symbol(conn, file_id, symbol("added", "added-body"))
        new_symbols = [row(conn, renamed_id), row(conn, modified_id), row(conn, added_id)]
        changes = process_version_changes(conn, old_symbols, new_symbols, version_id, {})
        check("rename is detected by exact hash", len(changes["renamed"]) == 1)
        check("removed symbol is tombstoned", row(conn, gone_id)["status"] == "removed")
        check("rename records lineage", row(conn, renamed_id)["renamed_from_id"] == old_id)
        edge = conn.execute("SELECT source_id FROM edges").fetchone()
        check("rename carries active edges forward", edge["source_id"] == renamed_id)
        check("modified symbols invalidate summaries", row(conn, modified_id)["has_summary"] == 0)
        diff_types = {item["change_type"] for item in conn.execute("SELECT change_type FROM version_diffs")}
        check("all diff classes are stored", {"added", "removed", "renamed", "modified"} <= diff_types)
        check("latest version can be retrieved", get_last_version(conn)["id"] == version_id)
        check("a temporary directory is not a Git repository", not is_git_repo(directory))
        conn.close()
    print("[OK] Phase 6 complete -- all checks passed.")


if __name__ == "__main__":
    main()

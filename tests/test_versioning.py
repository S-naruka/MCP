from src.graph.schema import get_connection, init_schema
from src.graph.store import insert_edge, upsert_file, upsert_symbol
from src.versioning.tombstone import process_version_changes
from src.versioning.version_store import record_version


def _symbol(name, content_hash):
    return {"name": name, "type": "function", "start_line": 1, "end_line": 2,
            "signature": f"def {name}():", "raw_docstring": None, "content_hash": content_hash}


def _row(conn, symbol_id):
    return dict(conn.execute("SELECT * FROM symbols WHERE id = ?", (symbol_id,)).fetchone())


def test_tombstone_rename_and_edge_carry_forward(tmp_path):
    conn = get_connection(tmp_path / "versions.db")
    try:
        init_schema(conn)
        file_id = upsert_file(conn, "module.py", "v1")
        old_id = upsert_symbol(conn, file_id, _symbol("old_name", "same-body"))
        removed_id = upsert_symbol(conn, file_id, _symbol("removed", "removed-body"))
        stable_id = upsert_symbol(conn, file_id, _symbol("stable", "stable-body"))
        insert_edge(conn, old_id, stable_id, "calls")
        old = [_row(conn, old_id), _row(conn, removed_id), _row(conn, stable_id)]
        version_id = record_version(conn, "commit-2", "2026-01-01T00:00:00+00:00")
        renamed_id = upsert_symbol(conn, file_id, _symbol("new_name", "same-body"))
        new = [_row(conn, renamed_id), _row(conn, stable_id)]

        changes = process_version_changes(conn, old, new, version_id, {})

        assert len(changes["renamed"]) == 1
        assert _row(conn, renamed_id)["renamed_from_id"] == old_id
        assert _row(conn, removed_id)["status"] == "removed"
        assert conn.execute("SELECT source_id FROM edges").fetchone()["source_id"] == renamed_id
        assert {row["change_type"] for row in conn.execute("SELECT change_type FROM version_diffs")} == {"renamed", "removed"}
    finally:
        conn.close()

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.graph.schema import create_vec_symbols, get_connection, get_db_path, init_schema, set_meta
from src.graph.store import (
    get_file_by_path, insert_edge, resolve_call_edges, retire_call_edges, upsert_file, upsert_symbol,
)
from src.parser.ast_parser import parse_source
from src.search.embeddings import check_embedding_model
from src.search.vector_store import upsert_embedding, vector_search
from src.tools.detect_changes import detect_changes
from src.versioning.tombstone import process_version_changes
from src.versioning.version_store import get_last_version, record_version


def _row(conn, symbol_id):
    return dict(conn.execute("SELECT * FROM symbols WHERE id = ?", (symbol_id,)).fetchone())


def test_default_database_path_is_unique_for_same_named_repositories(tmp_path):
    first = tmp_path / "customer-a" / "api"
    second = tmp_path / "customer-b" / "api"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    with patch.dict(os.environ, {"DATABASE_PATH": ""}):
        assert get_db_path(str(first)) != get_db_path(str(second))


def test_same_dimension_model_change_requires_reindex(tmp_path):
    conn = get_connection(tmp_path / "models.db")
    try:
        init_schema(conn)
        set_meta(conn, "embedding_model", "old-model")
        set_meta(conn, "embedding_dim", "3")
        with patch("src.search.embeddings.probe_embedding_dim", return_value=3):
            with pytest.raises(RuntimeError, match="reindex-embeddings"):
                check_embedding_model(conn, "new-model", "unused")
    finally:
        conn.close()


def test_vector_search_excludes_tombstones(tmp_path):
    conn = get_connection(tmp_path / "vectors.db")
    try:
        init_schema(conn)
        create_vec_symbols(conn, 3)
        parsed = parse_source("def removed():\n    pass\n\ndef active():\n    pass\n", "module.py")
        file_id = upsert_file(conn, "module.py", parsed.content_hash)
        removed_id, active_id = [upsert_symbol(conn, file_id, symbol) for symbol in parsed.symbols]
        upsert_embedding(conn, removed_id, [1, 0, 0])
        upsert_embedding(conn, active_id, [0.8, 0.2, 0])
        conn.execute("UPDATE symbols SET status = 'removed' WHERE id = ?", (removed_id,))
        conn.commit()

        assert vector_search(conn, [1, 0, 0], 1)[0][0] == active_id
    finally:
        conn.close()


def test_recomputed_call_edges_retire_obsolete_relationships(tmp_path):
    conn = get_connection(tmp_path / "edges.db")
    try:
        init_schema(conn)
        old = parse_source(
            "def a():\n    pass\n\ndef b():\n    pass\n\ndef caller():\n    a()\n", "module.py"
        )
        file_id = upsert_file(conn, "module.py", old.content_hash)
        old_ids = {symbol.name: upsert_symbol(conn, file_id, symbol) for symbol in old.symbols}
        resolve_call_edges(conn, file_id, old.symbols)

        new = parse_source(
            "def a():\n    pass\n\ndef b():\n    pass\n\ndef caller():\n    b()\n", "module.py"
        )
        for symbol in new.symbols:
            upsert_symbol(conn, file_id, symbol)
        retire_call_edges(conn, [old_ids["caller"]])
        resolve_call_edges(conn, file_id, new.symbols)

        live_targets = {
            row["target_id"] for row in conn.execute(
                "SELECT target_id FROM edges WHERE source_id = ? AND is_historical = 0",
                (old_ids["caller"],),
            )
        }
        assert live_targets == {old_ids["b"]}
    finally:
        conn.close()


def test_repository_wide_comparison_tracks_cross_file_move(tmp_path):
    conn = get_connection(tmp_path / "moves.db")
    try:
        init_schema(conn)
        old_file = upsert_file(conn, "old.py", "old-file")
        new_file = upsert_file(conn, "new.py", "new-file")
        symbol = {
            "name": "moved", "type": "function", "start_line": 1, "end_line": 2,
            "signature": "def moved():", "raw_docstring": None, "content_hash": "same-body",
        }
        old_id = upsert_symbol(conn, old_file, symbol)
        target_id = upsert_symbol(conn, old_file, {**symbol, "name": "target", "content_hash": "target"})
        insert_edge(conn, old_id, target_id, "calls")
        version_id = record_version(conn, "commit-2", "2026-01-01T00:00:00+00:00")
        new_id = upsert_symbol(conn, new_file, symbol)

        changes = process_version_changes(
            conn, [_row(conn, old_id)], [_row(conn, new_id)], version_id, {}
        )

        assert len(changes["renamed"]) == 1
        assert _row(conn, new_id)["renamed_from_id"] == old_id
        assert _row(conn, old_id)["status"] == "removed"
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_failed_change_detection_does_not_advance_last_version(tmp_path):
    source = tmp_path / "broken.py"
    source.write_text("def broken():\n    pass\n", encoding="utf-8")
    conn = get_connection(tmp_path / "atomic.db")
    try:
        init_schema(conn)
        record_version(conn, "commit-1", "2026-01-01T00:00:00+00:00")
        with (
            patch("src.tools.detect_changes.is_git_repo", return_value=True),
            patch("src.tools.detect_changes.get_current_commit", return_value="commit-2"),
            patch("src.tools.detect_changes.get_changed_files", return_value=["broken.py"]),
            patch("src.tools.detect_changes.parse_file", side_effect=RuntimeError("parse failed")),
        ):
            with pytest.raises(RuntimeError, match="parse failed"):
                await detect_changes(conn, str(tmp_path))

        assert get_last_version(conn)["commit_hash"] == "commit-1"
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_change_detection_refreshes_vector_and_file_summary(tmp_path):
    source = tmp_path / "module.py"
    source.write_text('def work():\n    """Old docs."""\n    return 1\n', encoding="utf-8")
    old = parse_source(source.read_text(encoding="utf-8"), str(source))
    conn = get_connection(tmp_path / "refresh.db")
    try:
        init_schema(conn)
        create_vec_symbols(conn, 3)
        file_id = upsert_file(conn, str(source), old.content_hash)
        symbol_id = upsert_symbol(conn, file_id, old.symbols[0])
        upsert_embedding(conn, symbol_id, [1, 0, 0])
        record_version(conn, "commit-1", "2026-01-01T00:00:00+00:00")
        source.write_text('def work():\n    """New docs."""\n    return 2\n', encoding="utf-8")

        with (
            patch("src.tools.detect_changes.is_git_repo", return_value=True),
            patch("src.tools.detect_changes.get_current_commit", return_value="commit-2"),
            patch("src.tools.detect_changes.get_changed_files", return_value=["module.py"]),
            patch("src.tools.detect_changes.embed_text", return_value=[0, 1, 0]),
        ):
            changes = await detect_changes(conn, str(tmp_path))

        assert [item["id"] for item in changes["modified"]] == [symbol_id]
        assert vector_search(conn, [0, 1, 0], 1)[0][0] == symbol_id
        assert "New docs." in get_file_by_path(conn, str(source))["file_summary"]
    finally:
        conn.close()

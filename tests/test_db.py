from __future__ import annotations

import json
from datetime import date

import pytest

from conftest import make_paper
from paper_radar.models import DeletedRecord
from paper_radar.storage.db import PaperStore, UpsertOutcome


@pytest.fixture
def store(tmp_path):
    s = PaperStore(tmp_path / "test.sqlite")
    yield s
    s.close()


def _clear_reindex(store: PaperStore) -> None:
    store.conn.execute("UPDATE papers SET needs_reindex=0")


def test_insert_then_unchanged_is_deduplicated(store):
    p = make_paper()
    with store.transaction():
        assert store.upsert_paper(p, {"ser"}) is UpsertOutcome.INSERTED
        assert store.upsert_paper(p, {"ser"}) is UpsertOutcome.UNCHANGED

    assert store.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 1
    row = store.get_paper_row(p.arxiv_id)
    assert row["needs_reindex"] == 1
    assert json.loads(row["authors_json"]) == ["A. Author", "B. Author"]
    assert row["first_submitted"].startswith("2025-01-01")
    assert store.get_tags(p.arxiv_id) == {"ser"}


def test_new_version_updates_and_flags_reindex(store):
    with store.transaction():
        store.upsert_paper(make_paper(versions=1))
        _clear_reindex(store)
        outcome = store.upsert_paper(make_paper(versions=2, abstract="Revised abstract."))

    assert outcome is UpsertOutcome.UPDATED
    row = store.get_paper_row("2501.00001")
    assert row["latest_version"] == 2
    assert row["abstract"] == "Revised abstract."
    assert row["needs_reindex"] == 1
    n_versions = store.conn.execute("SELECT COUNT(*) FROM paper_versions").fetchone()[0]
    assert n_versions == 2


def test_metadata_change_without_new_version_flags_reindex(store):
    with store.transaction():
        store.upsert_paper(make_paper())
        _clear_reindex(store)
        outcome = store.upsert_paper(make_paper(title="Corrected Title"))
    assert outcome is UpsertOutcome.UPDATED
    assert store.get_paper_row("2501.00001")["needs_reindex"] == 1


def test_unchanged_does_not_flag_reindex(store):
    with store.transaction():
        store.upsert_paper(make_paper())
        _clear_reindex(store)
        store.upsert_paper(make_paper(datestamp="2026-11-20"))
    row = store.get_paper_row("2501.00001")
    assert row["needs_reindex"] == 0
    assert row["oai_datestamp"] == "2026-11-20"


def test_older_version_is_ignored(store):
    with store.transaction():
        store.upsert_paper(make_paper(versions=3))
        assert store.upsert_paper(make_paper(versions=2)) is UpsertOutcome.STALE
    assert store.get_paper_row("2501.00001")["latest_version"] == 3


def test_deleted_record_marks_paper(store):
    with store.transaction():
        store.upsert_paper(make_paper())
        _clear_reindex(store)
        assert store.mark_deleted(DeletedRecord("2501.00001", "2026-12-01")) is (
            UpsertOutcome.DELETED
        )
        assert store.mark_deleted(DeletedRecord("2599.00000", "2026-12-01")) is (
            UpsertOutcome.SKIPPED
        )
    row = store.get_paper_row("2501.00001")
    assert row["deleted"] == 1 and row["needs_reindex"] == 1
    assert store.stats()["papers"] == 0


def test_transaction_rolls_back_on_error(store):
    with pytest.raises(RuntimeError), store.transaction():
        store.upsert_paper(make_paper())
        raise RuntimeError("boom")
    assert store.get_paper_row("2501.00001") is None


def test_checkpoints(store):
    assert store.last_harvested_date("cs:cs:CL") is None
    with store.transaction():
        store.mark_window_done("cs:cs:CL", date(2024, 1, 1), date(2024, 1, 31), "backfill", 5, 1)
        store.mark_window_done("cs:cs:CL", date(2024, 2, 1), date(2024, 2, 29), "backfill", 5, 1)
    assert store.is_window_done("cs:cs:CL", date(2024, 1, 1), date(2024, 1, 31))
    assert not store.is_window_done("cs:cs:SD", date(2024, 1, 1), date(2024, 1, 31))
    assert store.last_harvested_date("cs:cs:CL") == date(2024, 2, 29)


def test_replace_all_tags(store):
    with store.transaction():
        store.upsert_paper(make_paper(), {"ser"})
    store.replace_all_tags({"2501.00001": {"multimodal"}})
    assert store.get_tags("2501.00001") == {"multimodal"}


def test_schema_newer_than_code_is_rejected(tmp_path):
    path = tmp_path / "x.sqlite"
    s = PaperStore(path)
    s.conn.execute("PRAGMA user_version=999")
    s.conn.commit()
    s.close()
    with pytest.raises(RuntimeError):
        PaperStore(path)

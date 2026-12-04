from __future__ import annotations

from datetime import date

import pytest

from conftest import make_paper
from paper_radar.config import ArxivConfig
from paper_radar.ingest.filters import KeywordTagger
from paper_radar.ingest.harvest import Harvester, NotBackfilledError, month_windows
from paper_radar.models import DeletedRecord, OaiPage
from paper_radar.storage.db import PaperStore


def test_month_windows_split_calendar_months():
    assert list(month_windows(date(2024, 1, 15), date(2024, 3, 10))) == [
        (date(2024, 1, 15), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 29)),  # 閏年
        (date(2024, 3, 1), date(2024, 3, 10)),
    ]
    assert list(month_windows(date(2024, 12, 5), date(2025, 1, 2))) == [
        (date(2024, 12, 5), date(2024, 12, 31)),
        (date(2025, 1, 1), date(2025, 1, 2)),
    ]
    assert list(month_windows(date(2024, 2, 1), date(2024, 1, 1))) == []


class FakeClient:
    """依 (set, from, until) 回傳預先準備的頁面，可設定在某個窗丟例外。"""

    def __init__(self, pages=None, fail_on=None):
        self.pages = pages or {}
        self.fail_on = fail_on
        self.calls: list[tuple[str, date, date]] = []
        self.request_count = 0

    def list_records(self, set_spec, from_date, until_date):
        key = (set_spec, from_date, until_date)
        self.calls.append(key)
        self.request_count += 1
        if key == self.fail_on:
            raise RuntimeError("network down")
        yield from self.pages.get(key, [OaiPage([], [], None)])


@pytest.fixture
def store(tmp_path):
    s = PaperStore(tmp_path / "h.sqlite")
    yield s
    s.close()


CFG = ArxivConfig(sets=["cs:cs:CL"], categories=["cs.CL"])
TAGGER = KeywordTagger({"ser": ["speech emotion recognition"]})


def test_backfill_stores_filters_and_tags(store):
    jan = ("cs:cs:CL", date(2024, 1, 1), date(2024, 1, 31))
    client = FakeClient(
        {
            jan: [
                OaiPage([make_paper("2401.00001")], [], "tok"),
                OaiPage(
                    [make_paper("2401.00002", categories=("cs.CV",), title="Vision")],
                    [DeletedRecord("2401.00009", "2024-01-20")],
                    None,
                ),
            ]
        }
    )
    stats = Harvester(client, store, CFG, TAGGER, progress=lambda _: None).backfill(
        date(2024, 1, 1), date(2024, 2, 10)
    )

    assert stats.inserted == 1 and stats.skipped == 2  # cs.CV 跳過、不存在的刪除紀錄跳過
    assert store.get_paper_row("2401.00002") is None
    assert store.get_tags("2401.00001") == {"ser"}
    assert store.is_window_done(*jan)
    assert store.is_window_done("cs:cs:CL", date(2024, 2, 1), date(2024, 2, 10))


def test_backfill_resumes_after_failure_without_redoing_done_windows(store):
    feb = ("cs:cs:CL", date(2024, 2, 1), date(2024, 2, 29))
    failing = FakeClient(
        {feb: [OaiPage([make_paper("2402.00001")], [], None)]},
        fail_on=feb,
    )
    harvester = Harvester(failing, store, CFG, TAGGER, progress=lambda _: None)
    with pytest.raises(RuntimeError):
        harvester.backfill(date(2024, 1, 1), date(2024, 3, 31))

    assert store.is_window_done("cs:cs:CL", date(2024, 1, 1), date(2024, 1, 31))
    assert not store.is_window_done(*feb)
    assert store.get_paper_row("2402.00001") is None  # 失敗的窗整個回滾

    retry = FakeClient({feb: [OaiPage([make_paper("2402.00001")], [], None)]})
    Harvester(retry, store, CFG, TAGGER, progress=lambda _: None).backfill(
        date(2024, 1, 1), date(2024, 3, 31)
    )
    assert [c[1] for c in retry.calls] == [date(2024, 2, 1), date(2024, 3, 1)]
    assert store.get_paper_row("2402.00001") is not None


def test_daily_requires_backfill_first(store):
    with pytest.raises(RuntimeError, match="backfill"):
        Harvester(FakeClient(), store, CFG, TAGGER, progress=lambda _: None).daily(
            today=date(2026, 12, 4)
        )


def test_daily_checks_all_sets_before_fetching(store):
    cfg = ArxivConfig(sets=["cs:cs:CL", "cs:cs:SD"], categories=["cs.CL", "cs.SD"])
    with store.transaction():
        store.mark_window_done("cs:cs:CL", date(2026, 12, 1), date(2026, 12, 2), "backfill", 0, 1)
    client = FakeClient()
    with pytest.raises(NotBackfilledError) as exc:
        Harvester(client, store, cfg, TAGGER, progress=lambda _: None).daily(
            today=date(2026, 12, 4)
        )
    assert exc.value.sets == ["cs:cs:SD"]
    assert client.calls == []  # 一個請求都沒發


def test_daily_starts_from_last_harvested_date_inclusive(store):
    with store.transaction():
        store.mark_window_done("cs:cs:CL", date(2026, 12, 1), date(2026, 12, 2), "backfill", 0, 1)
    client = FakeClient()
    Harvester(client, store, CFG, TAGGER, progress=lambda _: None).daily(today=date(2026, 12, 4))
    assert client.calls == [("cs:cs:CL", date(2026, 12, 2), date(2026, 12, 4))]
    assert store.last_harvested_date("cs:cs:CL") == date(2026, 12, 4)

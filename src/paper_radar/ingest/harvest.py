"""回補（backfill）與每日增量（daily）流程。

- 回補：datestamp 從 start 到 end，按月切窗；每個 (set, 窗) 完成就寫 checkpoint，
  重跑會跳過已完成的窗。
- 每日：從該 set 最後抓到的日期（含當天，因為當天的紀錄可能稍後才補進來）抓到今天。
  upsert 是冪等的，重疊一天不會產生重複。
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime, timedelta

from paper_radar.config import ArxivConfig
from paper_radar.ingest.filters import KeywordTagger, in_target_categories
from paper_radar.ingest.oai_client import OaiClient
from paper_radar.storage.db import HarvestStats, PaperStore, UpsertOutcome

log = logging.getLogger(__name__)

ProgressFn = Callable[[str], None]


class NotBackfilledError(RuntimeError):
    """要做每日增量的 set 還沒有任何抓取紀錄。"""

    def __init__(self, sets: list[str]) -> None:
        super().__init__(f"{', '.join(sets)} 還沒有任何抓取紀錄，請先執行 backfill")
        self.sets = sets


def utc_today() -> date:
    return datetime.now(UTC).date()


def month_windows(start: date, end: date) -> Iterator[tuple[date, date]]:
    """把 [start, end] 切成日曆月的窗（含頭尾）。"""
    if start > end:
        return
    cur = start
    while cur <= end:
        next_month = date(cur.year + (cur.month // 12), cur.month % 12 + 1, 1)
        window_end = min(next_month - timedelta(days=1), end)
        yield cur, window_end
        cur = window_end + timedelta(days=1)


class Harvester:
    def __init__(
        self,
        client: OaiClient,
        store: PaperStore,
        config: ArxivConfig,
        tagger: KeywordTagger,
        progress: ProgressFn | None = None,
    ) -> None:
        self.client = client
        self.store = store
        self.cfg = config
        self.tagger = tagger
        self.progress = progress or (lambda msg: log.info(msg))

    def harvest_window(self, set_spec: str, start: date, end: date, kind: str) -> HarvestStats:
        """抓一個窗；整個窗在單一 transaction 內，失敗就回滾、不寫 checkpoint。"""
        stats = HarvestStats()
        requests_before = self.client.request_count
        n_records = 0
        with self.store.transaction():
            for page in self.client.list_records(set_spec, start, end):
                for paper in page.papers:
                    n_records += 1
                    if not in_target_categories(paper, self.cfg.categories):
                        stats.add(UpsertOutcome.SKIPPED)
                        continue
                    stats.add(self.store.upsert_paper(paper, self.tagger.tag(paper)))
                for record in page.deleted:
                    n_records += 1
                    stats.add(self.store.mark_deleted(record))
            self.store.mark_window_done(
                set_spec,
                start,
                end,
                kind,
                n_records=n_records,
                n_requests=self.client.request_count - requests_before,
            )
        return stats

    def backfill(
        self, start: date, end: date | None = None, sets: list[str] | None = None
    ) -> HarvestStats:
        end = end or utc_today()
        total = HarvestStats()
        for set_spec in sets or self.cfg.sets:
            for w_start, w_end in month_windows(start, end):
                if self.store.is_window_done(set_spec, w_start, w_end):
                    self.progress(f"[skip] {set_spec} {w_start}~{w_end}（已完成）")
                    continue
                stats = self.harvest_window(set_spec, w_start, w_end, kind="backfill")
                total.merge(stats)
                self.progress(f"[done] {set_spec} {w_start}~{w_end} {_fmt(stats)}")
        return total

    def daily(self, today: date | None = None, sets: list[str] | None = None) -> HarvestStats:
        today = today or utc_today()
        targets = sets or self.cfg.sets
        # 先檢查全部 set，避免抓了一半才發現有 set 沒回補過
        last_by_set = {s: self.store.last_harvested_date(s) for s in targets}
        missing = [s for s, last in last_by_set.items() if last is None]
        if missing:
            raise NotBackfilledError(missing)
        total = HarvestStats()
        for set_spec in targets:
            last = last_by_set[set_spec]
            assert last is not None
            start = min(last, today)
            stats = self.harvest_window(set_spec, start, today, kind="daily")
            total.merge(stats)
            self.progress(f"[daily] {set_spec} {start}~{today} {_fmt(stats)}")
        return total


def _fmt(s: HarvestStats) -> str:
    return (
        f"new={s.inserted} updated={s.updated} unchanged={s.unchanged} "
        f"deleted={s.deleted} stale={s.stale} skipped={s.skipped}"
    )

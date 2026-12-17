"""SQLite 儲存：arXiv id（不含版本）去重、版本更新判斷、關鍵字標記、抓取 checkpoint。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path

from paper_radar.models import DeletedRecord, Paper

SCHEMA_VERSION = 2  # v2：新增 manual_papers（CREATE IF NOT EXISTS，v1 資料庫自動升級）

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id            TEXT PRIMARY KEY,         -- 不含版本號
    latest_version      INTEGER NOT NULL,
    title               TEXT NOT NULL,
    abstract            TEXT NOT NULL,
    authors_json        TEXT NOT NULL,            -- JSON list
    authors_raw         TEXT NOT NULL DEFAULT '',
    submitter           TEXT,
    categories          TEXT NOT NULL,            -- 空白分隔，第一個為 primary
    primary_category    TEXT NOT NULL,
    comments            TEXT,
    journal_ref         TEXT,
    doi                 TEXT,
    license             TEXT,
    first_submitted     TEXT NOT NULL,            -- v1 日期，ISO 8601 UTC
    latest_version_date TEXT NOT NULL,
    oai_datestamp       TEXT NOT NULL,
    deleted             INTEGER NOT NULL DEFAULT 0,
    content_hash        TEXT NOT NULL,
    needs_reindex       INTEGER NOT NULL DEFAULT 1,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_papers_first_submitted ON papers(first_submitted);
CREATE INDEX IF NOT EXISTS idx_papers_needs_reindex ON papers(needs_reindex);

CREATE TABLE IF NOT EXISTS paper_versions (
    arxiv_id  TEXT NOT NULL,
    version   INTEGER NOT NULL,
    submitted TEXT NOT NULL,
    size      TEXT,
    PRIMARY KEY (arxiv_id, version)
);

CREATE TABLE IF NOT EXISTS paper_tags (
    arxiv_id TEXT NOT NULL,
    tag      TEXT NOT NULL,
    PRIMARY KEY (arxiv_id, tag)
);
CREATE INDEX IF NOT EXISTS idx_paper_tags_tag ON paper_tags(tag);

CREATE TABLE IF NOT EXISTS harvest_windows (
    set_spec     TEXT NOT NULL,
    window_start TEXT NOT NULL,                   -- datestamp 區間（含頭尾）
    window_end   TEXT NOT NULL,
    kind         TEXT NOT NULL,                   -- backfill | daily
    n_records    INTEGER NOT NULL DEFAULT 0,
    n_requests   INTEGER NOT NULL DEFAULT 0,
    completed_at TEXT NOT NULL,
    PRIMARY KEY (set_spec, window_start, window_end)
);

-- 用 `paper-radar add` 手動加入的論文（例如評估題庫用到、但不在目標分類或回補範圍內）
CREATE TABLE IF NOT EXISTS manual_papers (
    arxiv_id TEXT PRIMARY KEY,
    note     TEXT NOT NULL DEFAULT '',
    added_at TEXT NOT NULL
);
"""


class UpsertOutcome(StrEnum):
    INSERTED = "inserted"
    UPDATED = "updated"  # 新版本或 metadata 改變 → needs_reindex
    UNCHANGED = "unchanged"
    STALE = "stale"  # 收到比資料庫還舊的版本，忽略
    DELETED = "deleted"
    SKIPPED = "skipped"  # 不在目標類別


@dataclass
class HarvestStats:
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    stale: int = 0
    deleted: int = 0
    skipped: int = 0

    def add(self, outcome: UpsertOutcome) -> None:
        setattr(self, outcome.value, getattr(self, outcome.value) + 1)

    def merge(self, other: HarvestStats) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    @property
    def total(self) -> int:
        return sum(getattr(self, name) for name in self.__dataclass_fields__)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat(timespec="seconds")


class PaperStore:
    def __init__(self, path: Path | str, check_same_thread: bool = True) -> None:
        """check_same_thread=False 給網頁介面用（處理函式在 worker thread，呼叫端自行加鎖）。"""
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=check_same_thread)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _init_schema(self) -> None:
        current = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if current > SCHEMA_VERSION:
            raise RuntimeError(f"資料庫 schema 版本 {current} 比程式新（{SCHEMA_VERSION}）")
        self.conn.executescript(SCHEMA)
        self.conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> PaperStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self.conn
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise

    # ---- 論文 ----
    def upsert_paper(self, paper: Paper, tags: Iterable[str] = ()) -> UpsertOutcome:
        """寫入一篇論文（不 commit，呼叫端用 transaction() 包住）。"""
        row = self.conn.execute(
            "SELECT latest_version, content_hash, deleted FROM papers WHERE arxiv_id=?",
            (paper.arxiv_id,),
        ).fetchone()
        new_hash = paper.content_hash()
        now = _now()

        if row is not None and paper.latest_version < row["latest_version"]:
            return UpsertOutcome.STALE

        if row is not None and row["content_hash"] == new_hash and not row["deleted"]:
            self.conn.execute(
                "UPDATE papers SET oai_datestamp=MAX(oai_datestamp, ?) WHERE arxiv_id=?",
                (paper.oai_datestamp, paper.arxiv_id),
            )
            self._write_tags(paper.arxiv_id, tags)
            return UpsertOutcome.UNCHANGED

        values = {
            "arxiv_id": paper.arxiv_id,
            "latest_version": paper.latest_version,
            "title": paper.title,
            "abstract": paper.abstract,
            "authors_json": json.dumps(list(paper.authors), ensure_ascii=False),
            "authors_raw": paper.authors_raw,
            "submitter": paper.submitter,
            "categories": " ".join(paper.categories),
            "primary_category": paper.primary_category,
            "comments": paper.comments,
            "journal_ref": paper.journal_ref,
            "doi": paper.doi,
            "license": paper.license,
            "first_submitted": _iso(paper.first_submitted),
            "latest_version_date": _iso(paper.latest_version_date),
            "oai_datestamp": paper.oai_datestamp,
            "content_hash": new_hash,
            "now": now,
        }
        if row is None:
            self.conn.execute(
                """INSERT INTO papers (arxiv_id, latest_version, title, abstract, authors_json,
                    authors_raw, submitter, categories, primary_category, comments, journal_ref,
                    doi, license, first_submitted, latest_version_date, oai_datestamp, deleted,
                    content_hash, needs_reindex, created_at, updated_at)
                VALUES (:arxiv_id, :latest_version, :title, :abstract, :authors_json,
                    :authors_raw, :submitter, :categories, :primary_category, :comments,
                    :journal_ref, :doi, :license, :first_submitted, :latest_version_date,
                    :oai_datestamp, 0, :content_hash, 1, :now, :now)""",
                values,
            )
            outcome = UpsertOutcome.INSERTED
        else:
            self.conn.execute(
                """UPDATE papers SET latest_version=:latest_version, title=:title,
                    abstract=:abstract, authors_json=:authors_json, authors_raw=:authors_raw,
                    submitter=:submitter, categories=:categories,
                    primary_category=:primary_category, comments=:comments,
                    journal_ref=:journal_ref, doi=:doi, license=:license,
                    first_submitted=:first_submitted, latest_version_date=:latest_version_date,
                    oai_datestamp=:oai_datestamp, deleted=0, content_hash=:content_hash,
                    needs_reindex=1, updated_at=:now
                WHERE arxiv_id=:arxiv_id""",
                values,
            )
            outcome = UpsertOutcome.UPDATED

        self.conn.executemany(
            "INSERT OR REPLACE INTO paper_versions (arxiv_id, version, submitted, size) "
            "VALUES (?, ?, ?, ?)",
            [(paper.arxiv_id, v.version, _iso(v.submitted), v.size) for v in paper.versions],
        )
        self._write_tags(paper.arxiv_id, tags)
        return outcome

    def mark_deleted(self, record: DeletedRecord) -> UpsertOutcome:
        cur = self.conn.execute(
            "UPDATE papers SET deleted=1, needs_reindex=1, oai_datestamp=?, updated_at=? "
            "WHERE arxiv_id=? AND deleted=0",
            (record.oai_datestamp, _now(), record.arxiv_id),
        )
        return UpsertOutcome.DELETED if cur.rowcount else UpsertOutcome.SKIPPED

    def _write_tags(self, arxiv_id: str, tags: Iterable[str]) -> None:
        self.conn.execute("DELETE FROM paper_tags WHERE arxiv_id=?", (arxiv_id,))
        self.conn.executemany(
            "INSERT INTO paper_tags (arxiv_id, tag) VALUES (?, ?)",
            [(arxiv_id, t) for t in sorted(set(tags))],
        )

    def get_paper_row(self, arxiv_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM papers WHERE arxiv_id=?", (arxiv_id,)).fetchone()

    def get_tags(self, arxiv_id: str) -> set[str]:
        rows = self.conn.execute("SELECT tag FROM paper_tags WHERE arxiv_id=?", (arxiv_id,))
        return {r["tag"] for r in rows}

    def iter_title_abstracts(self) -> Iterator[tuple[str, str, str]]:
        yield from self.conn.execute("SELECT arxiv_id, title, abstract FROM papers")

    # ---- 向量索引 ----
    def pending_index_batch(self, limit: int) -> list[sqlite3.Row]:
        """取一批待索引的論文（含已刪除，呼叫端負責從索引移除），依 arxiv_id 排序。"""
        return self.conn.execute(
            """SELECT p.arxiv_id, p.title, p.abstract, p.categories, p.primary_category,
                      p.first_submitted, p.deleted,
                      (SELECT group_concat(tag, ' ') FROM paper_tags t
                        WHERE t.arxiv_id = p.arxiv_id) AS tags
               FROM papers p WHERE p.needs_reindex = 1 ORDER BY p.arxiv_id LIMIT ?""",
            (limit,),
        ).fetchall()

    def mark_indexed(self, arxiv_ids: Iterable[str]) -> None:
        with self.transaction():
            self.conn.executemany(
                "UPDATE papers SET needs_reindex=0 WHERE arxiv_id=?", [(i,) for i in arxiv_ids]
            )

    def ids_added_after(self, cutoff: date) -> set[str]:
        """cutoff 當天（UTC）之後才入庫的論文；評估時排除，讓語料固定為快照。"""
        rows = self.conn.execute(
            "SELECT arxiv_id FROM papers WHERE substr(created_at, 1, 10) > ?",
            (cutoff.isoformat(),),
        )
        return {r[0] for r in rows}

    def count_added_through(self, cutoff: date) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) FROM papers WHERE deleted=0 AND substr(created_at, 1, 10) <= ?",
            (cutoff.isoformat(),),
        ).fetchone()[0]

    def mark_all_for_reindex(self) -> int:
        with self.transaction():
            return self.conn.execute("UPDATE papers SET needs_reindex=1").rowcount

    def get_papers(self, arxiv_ids: Iterable[str]) -> dict[str, sqlite3.Row]:
        ids = list(arxiv_ids)
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self.conn.execute(
            f"SELECT arxiv_id, title, abstract, authors_json, categories, first_submitted "
            f"FROM papers WHERE arxiv_id IN ({marks})",
            ids,
        )
        return {r["arxiv_id"]: r for r in rows}

    def recent_papers(self, limit: int, tag: str | None = None) -> list[sqlite3.Row]:
        """依 v1 投稿日由新到舊；tag 為關鍵字標記（例如 ser），None 表示不限。"""
        where = "p.deleted = 0"
        args: list[object] = []
        if tag:
            where += (
                " AND EXISTS (SELECT 1 FROM paper_tags t"
                " WHERE t.arxiv_id = p.arxiv_id AND t.tag = ?)"
            )
            args.append(tag)
        args.append(limit)
        return self.conn.execute(
            f"""SELECT p.arxiv_id, p.title, p.abstract, p.primary_category, p.first_submitted,
                       (SELECT group_concat(tag, ' ') FROM paper_tags t
                         WHERE t.arxiv_id = p.arxiv_id) AS tags
                FROM papers p WHERE {where}
                ORDER BY p.first_submitted DESC, p.arxiv_id DESC LIMIT ?""",
            args,
        ).fetchall()

    def papers_added_on(self, day: date, tags: Iterable[str] = ()) -> list[sqlite3.Row]:
        """這天（UTC）第一次入庫、帶任一關鍵字標記的論文；tags 為空表示任何標記都算。"""
        wanted = sorted(set(tags))
        tag_filter = f" AND t.tag IN ({','.join('?' * len(wanted))})" if wanted else ""
        return self.conn.execute(
            f"""SELECT p.arxiv_id, p.title, p.abstract, p.authors_json, p.primary_category,
                       p.first_submitted,
                       (SELECT group_concat(tag, ' ') FROM paper_tags t
                         WHERE t.arxiv_id = p.arxiv_id) AS tags
                FROM papers p
                WHERE p.deleted = 0 AND substr(p.created_at, 1, 10) = ?
                  AND EXISTS (SELECT 1 FROM paper_tags t
                               WHERE t.arxiv_id = p.arxiv_id{tag_filter})
                ORDER BY p.arxiv_id""",
            [day.isoformat(), *wanted],
        ).fetchall()

    def replace_all_tags(self, tags_by_id: dict[str, set[str]]) -> None:
        with self.transaction():
            self.conn.execute("DELETE FROM paper_tags")
            self.conn.executemany(
                "INSERT INTO paper_tags (arxiv_id, tag) VALUES (?, ?)",
                [(pid, t) for pid, tags in tags_by_id.items() for t in sorted(tags)],
            )

    def mark_manual(self, arxiv_id: str, note: str = "") -> None:
        """記錄手動加入（重複加入時保留最早時間，更新備註）。"""
        self.conn.execute(
            "INSERT INTO manual_papers (arxiv_id, note, added_at) VALUES (?, ?, ?) "
            "ON CONFLICT(arxiv_id) DO UPDATE SET note=excluded.note",
            (arxiv_id, note, _now()),
        )

    def manual_ids(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT arxiv_id FROM manual_papers")}

    # ---- checkpoint ----
    def is_window_done(self, set_spec: str, start: date, end: date) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM harvest_windows WHERE set_spec=? AND window_start=? AND window_end=?",
            (set_spec, start.isoformat(), end.isoformat()),
        ).fetchone()
        return row is not None

    def mark_window_done(
        self, set_spec: str, start: date, end: date, kind: str, n_records: int, n_requests: int
    ) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO harvest_windows
               (set_spec, window_start, window_end, kind, n_records, n_requests, completed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (set_spec, start.isoformat(), end.isoformat(), kind, n_records, n_requests, _now()),
        )

    def last_harvested_date(self, set_spec: str) -> date | None:
        row = self.conn.execute(
            "SELECT MAX(window_end) AS d FROM harvest_windows WHERE set_spec=?", (set_spec,)
        ).fetchone()
        return date.fromisoformat(row["d"]) if row and row["d"] else None

    # ---- 統計 ----
    def stats(self) -> dict[str, object]:
        q = self.conn.execute
        return {
            "papers": q("SELECT COUNT(*) FROM papers WHERE deleted=0").fetchone()[0],
            "deleted": q("SELECT COUNT(*) FROM papers WHERE deleted=1").fetchone()[0],
            "needs_reindex": q("SELECT COUNT(*) FROM papers WHERE needs_reindex=1").fetchone()[0],
            "by_primary_category": dict(
                q(
                    "SELECT primary_category, COUNT(*) FROM papers WHERE deleted=0 "
                    "GROUP BY primary_category ORDER BY 2 DESC LIMIT 15"
                ).fetchall()
            ),
            "by_tag": dict(
                q(
                    "SELECT t.tag, COUNT(*) FROM paper_tags t JOIN papers p USING (arxiv_id) "
                    "WHERE p.deleted=0 GROUP BY t.tag ORDER BY 2 DESC"
                ).fetchall()
            ),
            "by_submit_month": dict(
                q(
                    "SELECT substr(first_submitted, 1, 7), COUNT(*) FROM papers WHERE deleted=0 "
                    "GROUP BY 1 ORDER BY 1"
                ).fetchall()
            ),
            "harvest_windows": q("SELECT COUNT(*) FROM harvest_windows").fetchone()[0],
            "manual": q("SELECT COUNT(*) FROM manual_papers").fetchone()[0],
        }

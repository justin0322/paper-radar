"""核心資料模型。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True, slots=True)
class PaperVersion:
    version: int
    submitted: datetime
    size: str | None = None


@dataclass(frozen=True, slots=True)
class Paper:
    """一篇論文的最新 metadata（來自 OAI-PMH arXivRaw）。

    arxiv_id 不含版本號，例如 "2408.12633" 或舊式 "cs/0112017"。
    """

    arxiv_id: str
    title: str
    abstract: str
    authors: tuple[str, ...]
    categories: tuple[str, ...]
    versions: tuple[PaperVersion, ...]
    oai_datestamp: str
    authors_raw: str = ""
    submitter: str | None = None
    comments: str | None = None
    journal_ref: str | None = None
    doi: str | None = None
    license: str | None = None
    set_specs: tuple[str, ...] = field(default_factory=tuple)

    @property
    def latest_version(self) -> int:
        return max(v.version for v in self.versions)

    @property
    def first_submitted(self) -> datetime:
        return min(self.versions, key=lambda v: v.version).submitted

    @property
    def latest_version_date(self) -> datetime:
        return max(self.versions, key=lambda v: v.version).submitted

    @property
    def primary_category(self) -> str:
        return self.categories[0] if self.categories else ""

    def content_hash(self) -> str:
        """會影響索引內容（向量或 payload）的欄位雜湊；任一改變就要重新索引。"""
        payload = {
            "title": self.title,
            "abstract": self.abstract,
            "authors": list(self.authors),
            "categories": list(self.categories),
            "latest_version": self.latest_version,
            "comments": self.comments,
            "journal_ref": self.journal_ref,
            "doi": self.doi,
        }
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True, slots=True)
class DeletedRecord:
    arxiv_id: str
    oai_datestamp: str


@dataclass(frozen=True, slots=True)
class OaiPage:
    """一頁 ListRecords 回應。"""

    papers: list[Paper]
    deleted: list[DeletedRecord]
    resumption_token: str | None
    complete_list_size: int | None = None

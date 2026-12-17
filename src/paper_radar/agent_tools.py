"""給 agent 用的工具：檢索、問答、查單篇、最新論文、每日摘要。回傳 JSON 友善的 dict。

不依賴 MCP 套件，方便在 CI 測試；MCP server（mcp_server.py）只負責把這些方法註冊成工具。
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from paper_radar.digest import clean_author
from paper_radar.ingest.parser import normalize_arxiv_id
from paper_radar.qa import ChatModel, SearchesPapers, answer_question
from paper_radar.retrieval import RetrievalSpec, all_spec_names
from paper_radar.storage.db import PaperStore

MAX_RESULTS = 30


def arxiv_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/abs/{arxiv_id}"


class ToolError(ValueError):
    """參數錯誤或找不到資料；MCP server 會把訊息回給呼叫端。"""


@dataclass(frozen=True)
class ToolSettings:
    default_retrieval: str
    context_k: int
    prompt_version: str
    translate: bool
    include_authors: bool
    keywords: Mapping[str, list[str]]
    digest_dir: Path


class PaperRadarTools:
    """retriever、llm 延遲建立：載入 bge-m3 與 reranker 要十幾秒，只查 SQLite 的工具不必等。

    GPU 模型與 SQLite 連線不是 thread-safe，所有呼叫以同一把鎖依序處理。
    """

    def __init__(
        self,
        store: PaperStore,
        settings: ToolSettings,
        make_retriever: Callable[[], SearchesPapers],
        make_llm: Callable[[], ChatModel],
    ) -> None:
        self.store = store
        self.settings = settings
        self._make_retriever = make_retriever
        self._make_llm = make_llm
        self._retriever: SearchesPapers | None = None
        self._llm: ChatModel | None = None
        self._lock = threading.Lock()

    @property
    def retriever(self) -> SearchesPapers:
        if self._retriever is None:
            self._retriever = self._make_retriever()
        return self._retriever

    @property
    def llm(self) -> ChatModel:
        if self._llm is None:
            self._llm = self._make_llm()
        return self._llm

    # ---- 工具 ----
    def search_papers(
        self, query: str, k: int = 10, retrieval: str | None = None
    ) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            raise ToolError("query 不可為空")
        spec = self._spec(retrieval)
        k = self._clamp(k)
        with self._lock:
            results = self.retriever.search(query, spec.mode, k, rerank=spec.rerank)
        return [
            {
                "rank": r.rank,
                "arxiv_id": r.arxiv_id,
                "title": r.title,
                "first_submitted": r.first_submitted,
                "score": round(r.score, 4),
                "url": arxiv_url(r.arxiv_id),
                "abstract": r.abstract,
            }
            for r in results
        ]

    def ask_papers(self, question: str) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ToolError("question 不可為空")
        s = self.settings
        with self._lock:
            r = answer_question(
                question,
                self.retriever,
                self.llm,
                s.context_k,
                self._spec(None),
                prompt_version=s.prompt_version,
                translate=s.translate,
                include_authors=s.include_authors,
            )
        cited = set(r.citations)
        return {
            "answer": r.answer,
            "refused": r.refused,
            "citations": r.citations,
            "invalid_citations": r.invalid_citations,
            "references": [
                {
                    "arxiv_id": c.arxiv_id,
                    "title": c.title,
                    "first_submitted": c.first_submitted,
                    "cited": c.arxiv_id in cited,
                    "url": arxiv_url(c.arxiv_id),
                }
                for c in r.contexts
            ],
            "retrieval_query": r.retrieval_query,
            "seconds": round(r.seconds, 1),
        }

    def get_paper(self, arxiv_id: str) -> dict[str, Any]:
        try:
            pid = normalize_arxiv_id(arxiv_id)
        except ValueError as exc:
            raise ToolError(str(exc)) from None
        with self._lock:
            row = self.store.get_paper_row(pid)
            tags = sorted(self.store.get_tags(pid)) if row else []
        if row is None or row["deleted"]:
            raise ToolError(f"資料庫沒有 {pid}（只收 eess.AS、cs.SD、cs.CL）")
        return {
            "arxiv_id": pid,
            "title": " ".join(row["title"].split()),
            "authors": [clean_author(a) for a in json.loads(row["authors_json"] or "[]")],
            "abstract": row["abstract"],
            "categories": row["categories"].split(),
            "primary_category": row["primary_category"],
            "first_submitted": (row["first_submitted"] or "")[:10],
            "latest_version": row["latest_version"],
            "comments": row["comments"],
            "journal_ref": row["journal_ref"],
            "doi": row["doi"],
            "tags": tags,
            "url": arxiv_url(pid),
        }

    def recent_papers(self, tag: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        if tag and tag not in self.settings.keywords:
            raise ToolError(f"未知的標記：{tag}（可用：{', '.join(self.settings.keywords)}）")
        with self._lock:
            rows = self.store.recent_papers(self._clamp(limit), tag or None)
        return [
            {
                "arxiv_id": r["arxiv_id"],
                "title": " ".join(r["title"].split()),
                "first_submitted": r["first_submitted"][:10],
                "primary_category": r["primary_category"],
                "tags": (r["tags"] or "").split(),
                "url": arxiv_url(r["arxiv_id"]),
            }
            for r in rows
        ]

    def list_tags(self) -> dict[str, list[str]]:
        return {tag: list(words) for tag, words in self.settings.keywords.items()}

    def get_digest(self, day: str | None = None) -> dict[str, Any]:
        folder = self.settings.digest_dir
        available = sorted((p.stem for p in folder.glob("*.md")), reverse=True)
        if day:
            try:
                target = date.fromisoformat(day).isoformat()
            except ValueError:
                raise ToolError(f"日期格式應為 YYYY-MM-DD：{day}") from None
        elif available:
            target = available[0]
        else:
            raise ToolError("還沒有任何新論文摘要（執行 paper-radar digest 產生）")
        path = folder / f"{target}.md"
        if not path.exists():
            recent = "、".join(available[:7]) or "無"
            raise ToolError(f"沒有 {target} 的摘要；最近有：{recent}")
        return {"date": target, "markdown": path.read_text(encoding="utf-8")}

    # ---- 內部 ----
    def _spec(self, text: str | None) -> RetrievalSpec:
        try:
            return RetrievalSpec.parse(text or self.settings.default_retrieval)
        except ValueError:
            choices = ", ".join(all_spec_names())
            raise ToolError(f"未知的檢索方式：{text}（可用：{choices}）") from None

    @staticmethod
    def _clamp(k: int) -> int:
        return max(1, min(int(k), MAX_RESULTS))

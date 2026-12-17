"""網頁介面的處理邏輯與 HTML 輸出；不依賴 Gradio，方便在 CI 測試。"""

from __future__ import annotations

import html
import re
import threading
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from paper_radar.qa import REFUSAL_MARK, ChatModel, QAResult, SearchesPapers, answer_question
from paper_radar.retrieval import RetrievalSpec, SearchResult

_CITE_TEXT = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)


def arxiv_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/abs/{arxiv_id}"


def linkify_citations(text: str) -> str:
    """把回答中的 arXiv:編號 換成連到 arXiv 摘要頁的 Markdown 連結。"""
    return _CITE_TEXT.sub(lambda m: f"[arXiv:{m.group(1)}]({arxiv_url(m.group(1))})", text)


def render_answer(r: QAResult) -> str:
    notes: list[str] = []
    body = r.answer
    if r.refused:
        notes.append("> **拒答**：參考論文不足以回答這個問題。")
        body = body.replace(REFUSAL_MARK, "", 1).strip()
    elif r.uncited:
        notes.append("> **注意**：回答沒有附任何出處，請勿採信。")
    if r.invalid_citations:
        bad = "、".join(r.invalid_citations)
        notes.append(f"> **注意**：引用了檢索結果以外的編號（{bad}），該部分可能不正確。")
    parts = [*notes, linkify_citations(body)] if notes else [linkify_citations(body)]
    parts.append(f"<sub>{r.seconds:.1f} 秒 · 參考 {len(r.contexts)} 篇</sub>")
    return "\n\n".join(parts)


@dataclass(frozen=True)
class PaperCard:
    arxiv_id: str
    title: str
    abstract: str
    date: str
    extra: str = ""  # 分數、標記等附加資訊
    highlight: bool = False  # 回答有引用


def render_cards(cards: Sequence[PaperCard], empty: str = "沒有結果。") -> str:
    if not cards:
        return f"<p>{html.escape(empty)}</p>"
    items = []
    for i, c in enumerate(cards, start=1):
        mark = "★ " if c.highlight else ""
        extra = f" · {html.escape(c.extra)}" if c.extra else ""
        items.append(
            '<details class="paper">'
            f"<summary><b>{i}. {mark}</b>"
            f'<a href="{arxiv_url(c.arxiv_id)}" target="_blank" rel="noopener">'
            f"{html.escape(c.title)}</a>"
            f"<br><small>arXiv:{html.escape(c.arxiv_id)} · {html.escape(c.date)}{extra}</small>"
            "</summary>"
            f"<p>{html.escape(c.abstract)}</p></details>"
        )
    return "\n".join(items)


def result_cards(results: Iterable[SearchResult], cited: Collection[str] = ()) -> list[PaperCard]:
    return [
        PaperCard(
            arxiv_id=r.arxiv_id,
            title=r.title,
            abstract=r.abstract,
            date=r.first_submitted,
            extra=f"分數 {r.score:.3f}" + (" · 回答有引用" if r.arxiv_id in cited else ""),
            highlight=r.arxiv_id in cited,
        )
        for r in results
    ]


class RecentSource(Protocol):
    def recent_papers(self, limit: int, tag: str | None = None) -> Sequence[Any]: ...


class Backend:
    """GPU 模型與 SQLite 連線都不是 thread-safe，所有請求以同一把鎖依序處理。"""

    def __init__(
        self,
        retriever: SearchesPapers,
        llm: ChatModel,
        store: RecentSource,
        context_k: int,
        prompt_version: str = "v1",
        translate: bool = False,
        include_authors: bool = False,
    ) -> None:
        self.prompt_version = prompt_version
        self.translate = translate
        self.include_authors = include_authors
        self.retriever = retriever
        self.llm = llm
        self.store = store
        self.context_k = context_k
        self._lock = threading.Lock()

    def ask(self, question: str, spec_name: str, k: int | None = None) -> tuple[str, str]:
        question = question.strip()
        if not question:
            return "請輸入問題。", ""
        spec = RetrievalSpec.parse(spec_name)
        try:
            with self._lock:
                r = answer_question(
                    question,
                    self.retriever,
                    self.llm,
                    k or self.context_k,
                    spec,
                    prompt_version=self.prompt_version,
                    translate=self.translate,
                    include_authors=self.include_authors,
                )
        except httpx.HTTPError as exc:
            return f"> **錯誤**：呼叫本機 LLM（Ollama）失敗：{exc}", ""
        cited = set(r.citations)
        return render_answer(r), render_cards(result_cards(r.contexts, cited))

    def search(self, query: str, spec_name: str, k: int) -> str:
        query = query.strip()
        if not query:
            return "<p>請輸入查詢。</p>"
        spec = RetrievalSpec.parse(spec_name)
        with self._lock:
            results = self.retriever.search(query, spec.mode, int(k), rerank=spec.rerank)
        return render_cards(result_cards(results))

    def recent(self, tag: str, limit: int) -> str:
        with self._lock:
            rows = self.store.recent_papers(int(limit), None if tag in ("", "all") else tag)
        cards = [
            PaperCard(
                arxiv_id=r["arxiv_id"],
                title=r["title"],
                abstract=r["abstract"],
                date=r["first_submitted"][:10],
                extra=" ".join(x for x in (r["primary_category"], r["tags"] or "") if x),
            )
            for r in rows
        ]
        return render_cards(cards, empty="這個標記目前沒有論文。")

from __future__ import annotations

from collections.abc import Collection

import httpx
import pytest

from conftest import make_paper
from paper_radar.index.store import SearchMode
from paper_radar.qa import REFUSAL_MARK, QAResult
from paper_radar.retrieval import SearchResult
from paper_radar.storage.db import PaperStore
from paper_radar.web.backend import (
    Backend,
    PaperCard,
    linkify_citations,
    render_answer,
    render_cards,
)

CTX = [
    SearchResult(
        1, "2401.00001", 0.9, "Robust SER <with> ASR errors", "Abstract one.", "2024-01-02"
    ),
    SearchResult(2, "2401.00002", 0.5, "Other paper", "Abstract two.", "2024-01-03"),
]


class _Retriever:
    def __init__(self) -> None:
        self.calls: list[tuple[str, SearchMode, int, bool]] = []

    def search(
        self,
        query: str,
        mode: SearchMode,
        k: int,
        rerank: bool = False,
        exclude: Collection[str] = (),
    ) -> list[SearchResult]:
        self.calls.append((query, mode, k, rerank))
        return CTX[:k]


class _LLM:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply

    def chat(self, messages: list[dict[str, str]]) -> str:
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_linkify_citations() -> None:
    out = linkify_citations("見 [arXiv:2401.00001v2]，以及 arXiv: 2401.00002。")
    assert "[arXiv:2401.00001](https://arxiv.org/abs/2401.00001)" in out
    assert "[arXiv:2401.00002](https://arxiv.org/abs/2401.00002)" in out


def test_render_answer_notes() -> None:
    ok = QAResult("q", "答 [arXiv:2401.00001]", False, ["2401.00001"], [], CTX)
    assert "拒答" not in render_answer(ok) and "https://arxiv.org/abs/2401.00001" in render_answer(
        ok
    )
    refused = QAResult("q", f"{REFUSAL_MARK}\n缺少資料", True, [], [], CTX)
    text = render_answer(refused)
    assert "**拒答**" in text and REFUSAL_MARK not in text and "缺少資料" in text
    bad = QAResult("q", "答 [arXiv:9999.99999]", False, ["9999.99999"], ["9999.99999"], CTX)
    assert "9999.99999" in render_answer(bad) and "**注意**" in render_answer(bad)
    assert "**注意**" in render_answer(QAResult("q", "沒有出處", False, [], [], CTX))


def test_render_cards_escapes_and_marks() -> None:
    out = render_cards(
        [PaperCard("2401.00001", "A <b>x</b> & y", "abs <i>", "2024-01-02", "", True)]
    )
    assert "&lt;b&gt;" in out and "&amp;" in out and "<i>" not in out
    assert "★" in out and 'href="https://arxiv.org/abs/2401.00001"' in out
    assert "沒有結果" in render_cards([])


def test_backend_ask_marks_cited_and_uses_spec() -> None:
    r = _Retriever()
    b = Backend(r, _LLM("答 [arXiv:2401.00002]"), store=None, context_k=6)  # type: ignore[arg-type]
    answer, refs = b.ask("  問題  ", "dense", 2)
    assert r.calls == [("問題", SearchMode.DENSE, 2, False)]
    assert "https://arxiv.org/abs/2401.00002" in answer
    assert refs.index("★") > refs.index("Robust SER")  # 只有第 2 篇有星號
    assert "&lt;with&gt;" in refs
    assert b.ask("   ", "dense") == ("請輸入問題。", "")


def test_backend_ask_reports_llm_error() -> None:
    b = Backend(_Retriever(), _LLM(httpx.ConnectError("down")), store=None, context_k=6)  # type: ignore[arg-type]
    answer, refs = b.ask("q", "hybrid+rerank")
    assert "錯誤" in answer and refs == ""


def test_backend_search_and_recent(tmp_path) -> None:  # type: ignore[no-untyped-def]
    store = PaperStore(tmp_path / "t.db")
    with store.transaction():
        store.upsert_paper(make_paper("2401.00001", title="Old SER"), tags=["ser"])
        store.upsert_paper(make_paper("2402.00002", title="New multimodal"), tags=["multimodal"])
    r = _Retriever()
    b = Backend(r, _LLM(""), store, context_k=6)
    assert "Robust SER" in b.search("q", "hybrid+rerank", 5)
    assert r.calls[-1] == ("q", SearchMode.HYBRID, 5, True)
    out = b.recent("all", 10)
    assert out.index("New multimodal") < out.index("Old SER")
    only_ser = b.recent("ser", 10)
    assert "Old SER" in only_ser and "New multimodal" not in only_ser
    assert "沒有論文" in b.recent("speech_llm", 10)
    store.close()


def test_build_app_smoke() -> None:
    pytest.importorskip("gradio")
    from paper_radar.web.app import build_app

    b = Backend(_Retriever(), _LLM(""), store=None, context_k=6)  # type: ignore[arg-type]
    demo = build_app(b, header="test", default_spec="hybrid+rerank", tags=["ser"])
    assert demo is not None

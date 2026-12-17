from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import pytest

from conftest import make_paper
from paper_radar.agent_tools import MAX_RESULTS, PaperRadarTools, ToolError, ToolSettings
from paper_radar.index.store import SearchMode
from paper_radar.retrieval import SearchResult
from paper_radar.storage.db import PaperStore

RESULTS = [
    SearchResult(1, "2501.00001", 0.91234, "SER paper", "Abstract one.", "2025-01-01"),
    SearchResult(2, "2501.00002", 0.5, "Other paper", "Abstract two.", "2025-01-02"),
]


class FakeRetriever:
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
        return RESULTS[:k]


class FakeLLM:
    def chat(self, messages: list[dict[str, str]]) -> str:
        return "答案 [arXiv:2501.00001]"


@pytest.fixture
def tools(tmp_path: Path) -> PaperRadarTools:
    # MCP server 在 worker thread 執行同步工具（正式啟動時也這樣開）
    store = PaperStore(tmp_path / "t.sqlite", check_same_thread=False)
    with store.transaction():
        store.upsert_paper(make_paper(arxiv_id="2501.00001"), tags=["ser"])
        store.upsert_paper(make_paper(arxiv_id="2501.00002", title="Other"), tags=["retrieval"])
    digests = tmp_path / "digests"
    digests.mkdir()
    (digests / "2026-12-16.md").write_text("# 舊", encoding="utf-8")
    (digests / "2026-12-17.md").write_text("# 新", encoding="utf-8")
    settings = ToolSettings(
        default_retrieval="hybrid+rerank",
        context_k=2,
        prompt_version="v2",
        translate=False,
        include_authors=False,
        keywords={"ser": ["emotion"], "retrieval": ["retrieval"]},
        digest_dir=digests,
    )
    return PaperRadarTools(store, settings, FakeRetriever, FakeLLM)


def test_models_are_created_lazily(tools: PaperRadarTools) -> None:
    tools.get_paper("2501.00001")
    tools.recent_papers()
    assert tools._retriever is None and tools._llm is None


def test_search_papers(tools: PaperRadarTools) -> None:
    out = tools.search_papers("  emotion  ", k=1)
    assert out == [
        {
            "rank": 1,
            "arxiv_id": "2501.00001",
            "title": "SER paper",
            "first_submitted": "2025-01-01",
            "score": 0.9123,
            "url": "https://arxiv.org/abs/2501.00001",
            "abstract": "Abstract one.",
        }
    ]
    retriever = tools.retriever
    assert isinstance(retriever, FakeRetriever)
    assert retriever.calls[0] == ("emotion", SearchMode.HYBRID, 1, True)
    tools.search_papers("x", k=999, retrieval="dense")
    assert retriever.calls[1][1:] == (SearchMode.DENSE, MAX_RESULTS, False)


@pytest.mark.parametrize(("query", "retrieval"), [("   ", None), ("x", "bm25")])
def test_search_papers_rejects_bad_input(
    tools: PaperRadarTools, query: str, retrieval: str | None
) -> None:
    with pytest.raises(ToolError):
        tools.search_papers(query, retrieval=retrieval)


def test_ask_papers_marks_cited_references(tools: PaperRadarTools) -> None:
    out = tools.ask_papers("SER 怎麼做？")
    assert out["answer"] == "答案 [arXiv:2501.00001]"
    assert out["refused"] is False and out["citations"] == ["2501.00001"]
    assert [(r["arxiv_id"], r["cited"]) for r in out["references"]] == [
        ("2501.00001", True),
        ("2501.00002", False),
    ]


def test_get_paper(tools: PaperRadarTools) -> None:
    out = tools.get_paper("https://arxiv.org/abs/2501.00001v1")
    assert out["arxiv_id"] == "2501.00001"
    assert out["authors"] == ["A. Author", "B. Author"]
    assert out["tags"] == ["ser"]
    assert out["categories"] == ["cs.CL", "eess.AS"]
    with pytest.raises(ToolError, match="沒有"):
        tools.get_paper("2999.99999")
    with pytest.raises(ToolError):
        tools.get_paper("not an id")


def test_recent_papers_and_tags(tools: PaperRadarTools) -> None:
    assert [p["arxiv_id"] for p in tools.recent_papers(tag="ser")] == ["2501.00001"]
    assert len(tools.recent_papers()) == 2
    with pytest.raises(ToolError, match="未知的標記"):
        tools.recent_papers(tag="nope")
    assert tools.list_tags() == {"ser": ["emotion"], "retrieval": ["retrieval"]}


def test_get_digest(tools: PaperRadarTools) -> None:
    assert tools.get_digest() == {"date": "2026-12-17", "markdown": "# 新"}
    assert tools.get_digest("2026-12-16")["markdown"] == "# 舊"
    with pytest.raises(ToolError, match="最近有：2026-12-17、2026-12-16"):
        tools.get_digest("2026-01-01")
    with pytest.raises(ToolError, match="日期格式"):
        tools.get_digest("yesterday")

from __future__ import annotations

import json
from collections.abc import Collection

import httpx

from paper_radar.config import QAConfig
from paper_radar.index.store import SearchMode
from paper_radar.qa import (
    REFUSAL_MARK,
    OllamaClient,
    answer_question,
    build_messages,
    extract_citations,
    is_refusal,
)
from paper_radar.retrieval import SearchResult

CTX = [
    SearchResult(1, "2401.13260", 0.5, "MF-AED-AEC", "Abstract one.", "2024-01-24"),
    SearchResult(2, "2409.15551", 0.4, "Revise, Reason, Recognize", "Abstract two.", "2024-09-23"),
]


def test_extract_citations_dedup_and_versions() -> None:
    text = "A [arXiv:2401.13260]. B [arXiv:2409.15551v2], C [ARXIV: 2401.13260] D arXiv:2501.00001"
    assert extract_citations(text) == ["2401.13260", "2409.15551", "2501.00001"]


def test_is_refusal() -> None:
    assert is_refusal(f"{REFUSAL_MARK}\n參考論文沒有提到 NNIME。")
    assert is_refusal(f"  {REFUSAL_MARK} 缺少資訊")
    assert not is_refusal("結論如下 [arXiv:2401.13260]")
    assert not is_refusal("")
    # 只有第一行算：內文提到標記不算拒答
    assert not is_refusal(f"答案 [arXiv:2401.13260]\n（不是{REFUSAL_MARK}）")


def test_build_messages_includes_ids_titles_and_question() -> None:
    msgs = build_messages("ASR 錯誤怎麼處理？", CTX)
    assert msgs[0]["role"] == "system" and REFUSAL_MARK in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "[arXiv:2401.13260] MF-AED-AEC（2024-01-24）" in user
    assert "問題：ASR 錯誤怎麼處理？" in user
    assert user.rstrip().endswith("請用繁體中文回答（技術名詞保留英文）。")
    en = build_messages("How are ASR errors handled?", CTX)[1]["content"]
    assert en.rstrip().endswith("Answer in English.")


class _FakeRetriever:
    def search(
        self,
        query: str,
        mode: SearchMode,
        k: int,
        rerank: bool = False,
        exclude: Collection[str] = (),
    ) -> list[SearchResult]:
        return [c for c in CTX if c.arxiv_id not in exclude][:k]


class _FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def chat(self, messages: list[dict[str, str]]) -> str:
        return self.reply


def test_answer_question_flags_invalid_and_uncited() -> None:
    r = answer_question(
        "q",
        _FakeRetriever(),
        _FakeLLM("A [arXiv:2401.13260] B [arXiv:2501.99999]"),
        2,
    )
    assert r.citations == ["2401.13260", "2501.99999"]
    assert r.invalid_citations == ["2501.99999"]
    assert not r.refused and not r.uncited

    r = answer_question("q", _FakeRetriever(), _FakeLLM("沒有出處的回答"), 2)
    assert r.uncited

    r = answer_question("q", _FakeRetriever(), _FakeLLM(f"{REFUSAL_MARK}\n沒有資料"), 2)
    assert r.refused and not r.uncited


def test_ollama_client_request_and_think_stripping() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"message": {"content": "<think>hmm</think>\n答案 [arXiv:2401.13260]"}}
        )

    cfg = QAConfig(model="m", seed=7, temperature=0.0)
    client = OllamaClient("http://ollama.test", cfg, transport=httpx.MockTransport(handler))
    assert client.chat([{"role": "user", "content": "q"}]) == "答案 [arXiv:2401.13260]"
    body = seen["body"]
    assert seen["path"] == "/api/chat"
    assert body["model"] == "m" and body["stream"] is False and body["think"] is False
    assert body["options"]["seed"] == 7 and body["options"]["temperature"] == 0.0

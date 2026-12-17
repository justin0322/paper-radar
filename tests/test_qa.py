from __future__ import annotations

import json
from collections.abc import Collection

import httpx

from paper_radar.config import QAConfig
from paper_radar.index.store import SearchMode
from paper_radar.qa import (
    PROMPTS,
    REFUSAL_MARK,
    OllamaClient,
    answer_question,
    build_context,
    build_messages,
    extract_citations,
    format_authors,
    is_refusal,
    translate_query,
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


def test_build_context_authors_only_when_enabled() -> None:
    authors = ("A. Mohamed", "H. Lee")
    ctx = [SearchResult(1, "2205.10643", 0.9, "SSL review", "Abs.", "2022-05-21", authors)]
    assert "作者" not in build_context(ctx)
    on = build_context(ctx, include_authors=True)
    assert on == "[arXiv:2205.10643] SSL review（2022-05-21）\n作者：A. Mohamed, H. Lee\nAbs."
    # 沒有作者資料時不輸出空的作者行
    assert "作者" not in build_context(CTX, include_authors=True)
    msgs = build_messages("誰寫的？", ctx, include_authors=True)
    assert "作者：A. Mohamed, H. Lee" in msgs[1]["content"]


def test_format_authors_truncates_long_lists() -> None:
    names = [f"Author {i}" for i in range(1, 13)]
    assert format_authors(names[:3]) == "Author 1, Author 2, Author 3"
    out = format_authors(names)
    assert out.startswith("Author 1, ") and "Author 10, et al.（共 12 位）" in out
    assert "Author 11" not in out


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


def test_prompt_versions_and_language_hint() -> None:
    v1 = build_messages("How?", CTX)
    v2 = build_messages("How?", CTX, prompt_version="v2")
    assert v1[0]["content"] == PROMPTS["v1"] and v2[0]["content"] == PROMPTS["v2"]
    assert v1[1]["content"].endswith("Answer in English.")
    assert "explanation line in English" in v2[1]["content"]
    assert build_messages("怎麼做？", CTX, prompt_version="v2")[1]["content"].endswith(
        "請用繁體中文回答（技術名詞保留英文）。"
    )


class _RecordingLLM:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return self.replies[len(self.calls) - 1]


class _QueryRecorder(_FakeRetriever):
    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query, mode, k, rerank=False, exclude=()):  # type: ignore[no-untyped-def]
        self.queries.append(query)
        return super().search(query, mode, k, rerank, exclude)


def test_translate_query_only_for_chinese() -> None:
    llm = _RecordingLLM(["A study on SER.\nHow are ASR errors handled?"])
    out = translate_query("ASR 錯誤怎麼處理？", llm)
    assert out == "A study on SER. How are ASR errors handled?"
    assert translate_query("Already English", llm) == "Already English"
    assert len(llm.calls) == 1


def test_answer_question_translates_for_retrieval_but_answers_original() -> None:
    llm = _RecordingLLM(["How are ASR errors handled?", "答 [arXiv:2401.00001]"])
    r = _QueryRecorder()
    res = answer_question("ASR 錯誤怎麼處理？", r, llm, 2, translate=True, prompt_version="v2")
    assert r.queries == ["How are ASR errors handled?"]
    assert res.retrieval_query == "How are ASR errors handled?"
    assert "問題：ASR 錯誤怎麼處理？" in llm.calls[1][1]["content"]
    assert llm.calls[1][0]["content"] == PROMPTS["v2"]

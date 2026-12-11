"""問答：混合檢索取前幾篇論文 → 本機 LLM（Ollama）只根據這些摘要回答 → 檢查引用。

- 每個說法要附 [arXiv:編號]，而且只能引用這次檢索給的論文；引用清單外的編號會被標為無效。
- 證據不足時，模型必須以固定標記開頭拒答，方便程式判斷與評估拒答正確率。
"""

from __future__ import annotations

import re
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from paper_radar.config import QAConfig
from paper_radar.index.store import SearchMode
from paper_radar.retrieval import RetrievalSpec, SearchResult

REFUSAL_MARK = "【無法回答】"

SYSTEM_PROMPT = f"""你是學術論文問答助理，只能根據使用者提供的「參考論文」（標題與摘要）回答。
規則：
1. 每個事實性的句子結尾都要標出處，格式為 [arXiv:編號]，只能引用參考論文清單中的編號。
2. 參考論文沒有寫到的內容，不要用自己的知識補充，也不要猜測。
3. 如果參考論文不足以回答問題，第一行只輸出「{REFUSAL_MARK}」，第二行簡短說明缺少什麼資訊；
   這種情況不要引用任何論文。不論問題是中文或英文，拒答標記都用「{REFUSAL_MARK}」。
4. 用與問題相同的語言回答（中文問題用繁體中文，技術名詞保留英文）。
5. 回答簡潔，條列重點即可。"""

_CITE = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def build_context(results: Sequence[SearchResult]) -> str:
    return "\n\n".join(
        f"[arXiv:{r.arxiv_id}] {r.title}（{r.first_submitted}）\n{r.abstract}" for r in results
    )


_CJK = re.compile(r"[一-鿿]")


def answer_language_hint(question: str) -> str:
    """系統提示的「用問題的語言回答」小模型常不遵守（參考論文多為英文），所以明確指定。"""
    if _CJK.search(question):
        return "請用繁體中文回答（技術名詞保留英文）。"
    return "Answer in English."


def build_messages(question: str, results: Sequence[SearchResult]) -> list[dict[str, str]]:
    user = (
        f"參考論文：\n\n{build_context(results)}\n\n問題：{question}\n\n"
        f"{answer_language_hint(question)}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def extract_citations(text: str) -> list[str]:
    """依出現順序、去重。"""
    seen: dict[str, None] = {}
    for m in _CITE.finditer(text):
        seen.setdefault(m.group(1), None)
    return list(seen)


def is_refusal(text: str) -> bool:
    first = text.strip().splitlines()[0] if text.strip() else ""
    return REFUSAL_MARK in first


class OllamaClient:
    def __init__(
        self, base_url: str, config: QAConfig, transport: httpx.BaseTransport | None = None
    ):
        self.config = config
        self._http = httpx.Client(base_url=base_url, timeout=config.timeout_s, transport=transport)

    def chat(self, messages: list[dict[str, str]]) -> str:
        r = self._http.post(
            "/api/chat",
            json={
                "model": self.config.model,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": self.config.temperature,
                    "seed": self.config.seed,
                    "num_ctx": self.config.num_ctx,
                },
            },
        )
        r.raise_for_status()
        return _THINK.sub("", r.json()["message"]["content"]).strip()

    def close(self) -> None:
        self._http.close()


@dataclass
class QAResult:
    question: str
    answer: str
    refused: bool
    citations: list[str]
    invalid_citations: list[str]  # 引用了檢索結果以外的編號
    contexts: list[SearchResult] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def uncited(self) -> bool:
        """沒有拒答、卻一篇都沒引用。"""
        return not self.refused and not self.citations


class SearchesPapers(Protocol):
    def search(
        self,
        query: str,
        mode: SearchMode,
        k: int,
        rerank: bool = False,
        exclude: Collection[str] = (),
    ) -> list[SearchResult]: ...


class ChatModel(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> str: ...


def answer_question(
    question: str,
    retriever: SearchesPapers,
    llm: ChatModel,
    context_k: int,
    spec: RetrievalSpec | None = None,
    exclude: Collection[str] = (),
) -> QAResult:
    """exclude：不可當參考論文的 arXiv id（評估時排除語料快照之後才入庫的論文）。"""
    spec = spec or RetrievalSpec(SearchMode.HYBRID, rerank=True)
    start = time.monotonic()
    contexts = retriever.search(question, spec.mode, context_k, rerank=spec.rerank, exclude=exclude)
    text = llm.chat(build_messages(question, contexts))
    cited = extract_citations(text)
    allowed = {r.arxiv_id for r in contexts}
    return QAResult(
        question=question,
        answer=text,
        refused=is_refusal(text),
        citations=cited,
        invalid_citations=[c for c in cited if c not in allowed],
        contexts=contexts,
        seconds=time.monotonic() - start,
    )

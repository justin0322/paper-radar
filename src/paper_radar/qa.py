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

# 每次修改 prompt 都新增一個版本，舊版保留，評估結果才能重現與比較。
PROMPTS: dict[str, str] = {
    # v1：初版
    "v1": f"""你是學術論文問答助理，只能根據使用者提供的「參考論文」（標題與摘要）回答。
規則：
1. 每個事實性的句子結尾都要標出處，格式為 [arXiv:編號]，只能引用參考論文清單中的編號。
2. 參考論文沒有寫到的內容，不要用自己的知識補充，也不要猜測。
3. 如果參考論文不足以回答問題，第一行只輸出「{REFUSAL_MARK}」，第二行簡短說明缺少什麼資訊；
   這種情況不要引用任何論文。不論問題是中文或英文，拒答標記都用「{REFUSAL_MARK}」。
4. 用與問題相同的語言回答（中文問題用繁體中文，技術名詞保留英文）。
5. 回答簡潔，條列重點即可。""",
    # v2：針對驗證題的兩個問題：中文問題對英文摘要時過度拒答、英文題的拒答說明用中文
    "v2": f"""你是學術論文問答助理，只能根據使用者提供的「參考論文」（標題與摘要）回答。
參考論文多為英文，問題可能是中文或英文。判斷能否回答時，只看摘要的內容是否回答了問題；
不要因為語言不同、用詞不同，或問題沒有寫出論文名稱，就認為參考論文沒有提到。
規則：
1. 每個事實性的句子結尾都要標出處，格式為 [arXiv:編號]，只能引用參考論文清單中的編號。
2. 參考論文沒有寫到的內容，不要用自己的知識補充，也不要猜測。
3. 只有在所有參考論文的摘要都沒有回答問題時才拒答：第一行只輸出「{REFUSAL_MARK}」，
   第二行用與問題相同的語言簡短說明缺少什麼資訊；這種情況不要引用任何論文。
   不論問題是中文或英文，拒答標記都用「{REFUSAL_MARK}」。
4. 用與問題相同的語言回答（中文問題用繁體中文，技術名詞保留英文）。
5. 回答簡潔，條列重點即可。""",
}
SYSTEM_PROMPT = PROMPTS["v1"]

TRANSLATE_PROMPT = (
    "Translate the user's question into English for searching academic paper abstracts. "
    "Keep technical terms, dataset names and numbers. Output only the translated question."
)

_CITE = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


MAX_CONTEXT_AUTHORS = 10  # 大型合作論文可能有上百位作者，只列前幾位


def format_authors(authors: Sequence[str], limit: int = MAX_CONTEXT_AUTHORS) -> str:
    if len(authors) <= limit:
        return ", ".join(authors)
    return f"{', '.join(authors[:limit])}, et al.（共 {len(authors)} 位）"


def build_context(results: Sequence[SearchResult], include_authors: bool = False) -> str:
    def one(r: SearchResult) -> str:
        head = f"[arXiv:{r.arxiv_id}] {r.title}（{r.first_submitted}）"
        if include_authors and r.authors:
            head += f"\n作者：{format_authors(r.authors)}"
        return f"{head}\n{r.abstract}"

    return "\n\n".join(one(r) for r in results)


_CJK = re.compile(r"[一-鿿]")


def is_chinese(text: str) -> bool:
    return bool(_CJK.search(text))


def answer_language_hint(question: str, prompt_version: str = "v1") -> str:
    """系統提示的「用問題的語言回答」小模型常不遵守（參考論文多為英文），所以明確指定。"""
    if is_chinese(question):
        return "請用繁體中文回答（技術名詞保留英文）。"
    if prompt_version == "v1":
        return "Answer in English."
    return "Answer in English. If you cannot answer, write the explanation line in English too."


def build_messages(
    question: str,
    results: Sequence[SearchResult],
    prompt_version: str = "v1",
    include_authors: bool = False,
) -> list[dict[str, str]]:
    user = (
        f"參考論文：\n\n{build_context(results, include_authors)}\n\n問題：{question}\n\n"
        f"{answer_language_hint(question, prompt_version)}"
    )
    return [
        {"role": "system", "content": PROMPTS[prompt_version]},
        {"role": "user", "content": user},
    ]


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
    retrieval_query: str = ""  # 實際拿去檢索的查詢（開啟翻譯時為英文）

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


def translate_query(question: str, llm: ChatModel) -> str:
    """中文問題翻成英文再檢索（摘要多為英文）；英文問題原樣回傳。"""
    if not is_chinese(question):
        return question
    out = llm.chat(
        [{"role": "system", "content": TRANSLATE_PROMPT}, {"role": "user", "content": question}]
    ).strip()
    # 問題可能有好幾句，模型會分行輸出；全部保留，只壓成一行
    return " ".join(out.split()) if out else question


def answer_question(
    question: str,
    retriever: SearchesPapers,
    llm: ChatModel,
    context_k: int,
    spec: RetrievalSpec | None = None,
    exclude: Collection[str] = (),
    prompt_version: str = "v1",
    translate: bool = False,
    include_authors: bool = False,
) -> QAResult:
    """exclude：不可當參考論文的 arXiv id（評估時排除語料快照之後才入庫的論文）。

    translate：中文問題先翻成英文再檢索與 rerank；回答仍針對原始問題、用原本的語言。
    include_authors：參考論文附上作者（只影響送進 LLM 的內容，不影響檢索）。
    """
    spec = spec or RetrievalSpec(SearchMode.HYBRID, rerank=True)
    start = time.monotonic()
    query = translate_query(question, llm) if translate else question
    contexts = retriever.search(query, spec.mode, context_k, rerank=spec.rerank, exclude=exclude)
    text = llm.chat(build_messages(question, contexts, prompt_version, include_authors))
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
        retrieval_query=query,
    )

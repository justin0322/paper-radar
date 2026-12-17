"""檢索：查詢向量化 → Qdrant（dense / sparse / hybrid）→（可選）cross-encoder rerank。"""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass

from paper_radar.index.embedder import Embedder, paper_text
from paper_radar.index.reranker import Reranker
from paper_radar.index.store import PaperIndex, SearchMode
from paper_radar.storage.db import PaperStore

RERANK_SUFFIX = "+rerank"


@dataclass(frozen=True)
class RetrievalSpec:
    mode: SearchMode
    rerank: bool = False

    @classmethod
    def parse(cls, text: str) -> RetrievalSpec:
        """'hybrid'、'dense+rerank' 這類字串 → RetrievalSpec。"""
        rerank = text.endswith(RERANK_SUFFIX)
        base = text.removesuffix(RERANK_SUFFIX)
        try:
            return cls(SearchMode(base), rerank)
        except ValueError:
            choices = ", ".join(all_spec_names())
            raise ValueError(f"未知的檢索方式：{text}（可用：{choices}）") from None

    def __str__(self) -> str:
        return f"{self.mode.value}{RERANK_SUFFIX if self.rerank else ''}"


def all_spec_names() -> list[str]:
    return [m.value for m in SearchMode] + [f"{m.value}{RERANK_SUFFIX}" for m in SearchMode]


@dataclass(frozen=True)
class SearchResult:
    rank: int
    arxiv_id: str
    score: float
    title: str
    abstract: str
    first_submitted: str  # YYYY-MM-DD
    authors: tuple[str, ...] = ()


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        index: PaperIndex,
        store: PaperStore,
        prefetch_k: int = 100,
        reranker: Reranker | None = None,
        rerank_candidates: int = 50,
    ) -> None:
        self.embedder = embedder
        self.index = index
        self.store = store
        self.prefetch_k = prefetch_k
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates

    def search_ids(
        self,
        query: str,
        mode: SearchMode,
        k: int,
        exclude: Collection[str] = (),
        rerank: bool = False,
    ) -> list[tuple[str, float]]:
        q = self.embedder.embed([query])[0]
        depth = max(k, self.rerank_candidates) if rerank else k
        hits = [
            (h.arxiv_id, h.score)
            for h in self.index.search(q, mode, depth, self.prefetch_k, exclude=exclude)
        ]
        if not rerank:
            return hits
        if self.reranker is None:
            raise RuntimeError("沒有設定 reranker")
        rows = self.store.get_papers(pid for pid, _ in hits)
        cands = [pid for pid, _ in hits if pid in rows]
        scores = self.reranker.score(
            query, [paper_text(rows[p]["title"], rows[p]["abstract"]) for p in cands]
        )
        # 分數相同時保留第一階段的名次（sorted 是穩定排序）
        ranked = sorted(zip(cands, scores, strict=True), key=lambda x: -x[1])
        return ranked[:k]

    def search(
        self,
        query: str,
        mode: SearchMode,
        k: int,
        rerank: bool = False,
        exclude: Collection[str] = (),
    ) -> list[SearchResult]:
        hits = self.search_ids(query, mode, k, exclude=exclude, rerank=rerank)
        rows = self.store.get_papers(pid for pid, _ in hits)
        return [
            SearchResult(
                rank=i,
                arxiv_id=pid,
                score=score,
                title=rows[pid]["title"],
                abstract=rows[pid]["abstract"],
                first_submitted=rows[pid]["first_submitted"][:10],
                authors=tuple(json.loads(rows[pid]["authors_json"] or "[]")),
            )
            for i, (pid, score) in enumerate(hits, start=1)
            if pid in rows
        ]

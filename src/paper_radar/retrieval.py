"""檢索：查詢向量化 → Qdrant（dense / sparse / hybrid）→ 從 SQLite 補上標題與摘要。"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

from paper_radar.index.embedder import Embedder
from paper_radar.index.store import PaperIndex, SearchMode
from paper_radar.storage.db import PaperStore


@dataclass(frozen=True)
class SearchResult:
    rank: int
    arxiv_id: str
    score: float
    title: str
    abstract: str
    first_submitted: str  # YYYY-MM-DD


class Retriever:
    def __init__(
        self, embedder: Embedder, index: PaperIndex, store: PaperStore, prefetch_k: int = 100
    ) -> None:
        self.embedder = embedder
        self.index = index
        self.store = store
        self.prefetch_k = prefetch_k

    def search_ids(
        self, query: str, mode: SearchMode, k: int, exclude: Collection[str] = ()
    ) -> list[tuple[str, float]]:
        q = self.embedder.embed([query])[0]
        hits = self.index.search(q, mode, k, self.prefetch_k, exclude=exclude)
        return [(h.arxiv_id, h.score) for h in hits]

    def search(self, query: str, mode: SearchMode, k: int) -> list[SearchResult]:
        hits = self.search_ids(query, mode, k)
        rows = self.store.get_papers(pid for pid, _ in hits)
        return [
            SearchResult(
                rank=i,
                arxiv_id=pid,
                score=score,
                title=rows[pid]["title"],
                abstract=rows[pid]["abstract"],
                first_submitted=rows[pid]["first_submitted"][:10],
            )
            for i, (pid, score) in enumerate(hits, start=1)
            if pid in rows
        ]

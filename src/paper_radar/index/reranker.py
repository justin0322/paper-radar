"""Cross-encoder reranker：把（問題, 論文標題＋摘要）成對送進模型打分，重新排序候選論文。

預設 BAAI/bge-reranker-v2-m3：多語，中文問題對英文摘要也能直接打分。
與 embedder 相同，torch / FlagEmbedding 只在真的要用時才 import。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from paper_radar.config import RerankConfig


class Reranker(Protocol):
    name: str

    def score(self, query: str, docs: Sequence[str]) -> list[float]: ...


class BgeReranker:
    def __init__(self, config: RerankConfig) -> None:
        try:
            from FlagEmbedding import FlagReranker
        except ImportError as exc:  # pragma: no cover - 取決於安裝方式
            raise RuntimeError("需要選用相依：uv sync --extra embed") from exc
        self.name = config.model
        self._config = config
        self._model = FlagReranker(config.model, use_fp16=config.fp16)

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        if not docs:
            return []
        scores = self._model.compute_score(
            [[query, d] for d in docs],
            batch_size=self._config.batch_size,
            max_length=self._config.max_length,
            normalize=True,  # sigmoid 到 0～1，方便閱讀；不影響排序
        )
        if isinstance(scores, float):  # 只有一篇時回傳純量
            scores = [scores]
        return [float(s) for s in scores]

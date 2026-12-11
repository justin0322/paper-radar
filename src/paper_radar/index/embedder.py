"""文字向量化：bge-m3 同時產生 dense 與 sparse（lexical weights）向量。

torch / FlagEmbedding 是選用相依（`uv sync --extra embed`），只在真的要向量化時才 import，
所以單元測試與 CI 可以用 FakeEmbedder，不必安裝數 GB 的套件。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from paper_radar.config import EmbeddingConfig


@dataclass(frozen=True)
class Embedding:
    dense: list[float]
    sparse: dict[int, float]  # token id → 權重


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[Embedding]: ...


def paper_text(title: str, abstract: str) -> str:
    """建索引用的文字：標題＋摘要。"""
    return f"{title.strip()}\n\n{abstract.strip()}"


class BgeM3Embedder:
    """BAAI/bge-m3：dense 1024 維（已正規化，配 cosine），sparse 為各 token 的權重。"""

    dim = 1024

    def __init__(self, config: EmbeddingConfig) -> None:
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:  # pragma: no cover - 取決於安裝方式
            raise RuntimeError("需要選用相依：uv sync --extra embed") from exc
        self.name = config.model
        self._config = config
        self._model = BGEM3FlagModel(config.model, use_fp16=config.fp16)

    def embed(self, texts: Sequence[str]) -> list[Embedding]:
        if not texts:
            return []
        out = self._model.encode(
            list(texts),
            batch_size=self._config.batch_size,
            max_length=self._config.max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        return [
            Embedding(
                dense=[float(x) for x in dense],
                sparse={int(k): float(v) for k, v in weights.items() if float(v) > 0},
            )
            for dense, weights in zip(out["dense_vecs"], out["lexical_weights"], strict=True)
        ]

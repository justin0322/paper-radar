"""Qdrant 向量索引：一個 collection 同時存 dense 與 sparse 向量，支援三種檢索模式。"""

from __future__ import annotations

import uuid
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from qdrant_client import QdrantClient, models

from paper_radar.index.embedder import Embedding

DENSE = "dense"
SPARSE = "sparse"


class SearchMode(StrEnum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"  # dense 與 sparse 各取 prefetch_k 筆，以 Reciprocal Rank Fusion 合併


@dataclass(frozen=True)
class IndexDoc:
    arxiv_id: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class Hit:
    arxiv_id: str
    score: float


def point_id(arxiv_id: str) -> str:
    """Qdrant 的 point id 只能是整數或 UUID；用 arXiv id 產生固定的 UUID，重複寫入會覆蓋。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"arxiv:{arxiv_id}"))


def _sparse(e: Embedding) -> models.SparseVector:
    indices = sorted(e.sparse)
    return models.SparseVector(indices=indices, values=[e.sparse[i] for i in indices])


class PaperIndex:
    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self, recreate: bool = False) -> None:
        if recreate and self.exists():
            self.client.delete_collection(self.collection)
        if self.exists():
            info = self.client.get_collection(self.collection)
            dense = info.config.params.vectors[DENSE]  # type: ignore[index]
            if dense.size != self.dim:
                raise RuntimeError(
                    f"collection {self.collection} 的 dense 維度是 {dense.size}，"
                    f"目前模型是 {self.dim}；請用 --rebuild 重建"
                )
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)
            },
            # bge-m3 的 sparse 權重已由模型學好，不再套 IDF
            sparse_vectors_config={SPARSE: models.SparseVectorParams()},
        )

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def upsert(self, docs: Sequence[IndexDoc], embeddings: Sequence[Embedding]) -> None:
        points = [
            models.PointStruct(
                id=point_id(d.arxiv_id),
                vector={DENSE: e.dense, SPARSE: _sparse(e)},
                payload={"arxiv_id": d.arxiv_id, **d.payload},
            )
            for d, e in zip(docs, embeddings, strict=True)
        ]
        if points:
            self.client.upsert(self.collection, points=points, wait=True)

    def delete(self, arxiv_ids: Iterable[str]) -> None:
        ids = [point_id(i) for i in arxiv_ids]
        if ids:
            self.client.delete(
                self.collection, points_selector=models.PointIdsList(points=ids), wait=True
            )

    def search(
        self,
        query: Embedding,
        mode: SearchMode,
        k: int,
        prefetch_k: int = 100,
        exclude: Collection[str] = (),
    ) -> list[Hit]:
        """exclude：要排除的 arXiv id（例如評估時排除語料快照之後才入庫的論文）。

        排除條件同時套在 prefetch 與最終查詢，所以 hybrid 的兩路候選數不會因排除而變少。
        """
        flt = (
            models.Filter(must_not=[models.HasIdCondition(has_id=[point_id(i) for i in exclude])])
            if exclude
            else None
        )
        common: dict[str, Any] = {"limit": k, "with_payload": ["arxiv_id"], "query_filter": flt}
        if mode is SearchMode.DENSE:
            res = self.client.query_points(
                self.collection, query=query.dense, using=DENSE, **common
            )
        elif mode is SearchMode.SPARSE:
            res = self.client.query_points(
                self.collection, query=_sparse(query), using=SPARSE, **common
            )
        else:
            n = max(prefetch_k, k)
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=query.dense, using=DENSE, limit=n, filter=flt),
                    models.Prefetch(query=_sparse(query), using=SPARSE, limit=n, filter=flt),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                **common,
            )
        return [Hit(arxiv_id=p.payload["arxiv_id"], score=p.score) for p in res.points]  # type: ignore[index]

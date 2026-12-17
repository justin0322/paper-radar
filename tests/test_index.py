from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest
from qdrant_client import QdrantClient

from conftest import make_paper
from paper_radar.index.embedder import Embedding, paper_text
from paper_radar.index.indexer import index_pending
from paper_radar.index.store import Hit, PaperIndex, SearchMode, point_id, rrf_fuse
from paper_radar.models import DeletedRecord
from paper_radar.retrieval import RetrievalSpec, Retriever, all_spec_names
from paper_radar.storage.db import PaperStore


def _h(word: str, mod: int) -> int:
    return int(hashlib.md5(word.encode()).hexdigest(), 16) % mod


class FakeEmbedder:
    """詞袋式假 embedder：dense 是雜湊詞頻向量（正規化），sparse 是詞的雜湊 id。"""

    name = "fake"
    dim = 32

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> list[Embedding]:
        self.calls += 1
        out = []
        for t in texts:
            words = re.findall(r"[a-z]+", t.lower())
            dense = [0.0] * self.dim
            for w in words:
                dense[_h(w, self.dim)] += 1.0
            norm = math.sqrt(sum(x * x for x in dense)) or 1.0
            out.append(
                Embedding(
                    dense=[x / norm for x in dense], sparse={_h(w, 10_000): 1.0 for w in words}
                )
            )
        return out


PAPERS = [
    ("2501.00001", "Speech emotion recognition with wav2vec", "Emotion from speech audio."),
    ("2501.00002", "Retrieval augmented generation for QA", "Dense retrieval and reranking."),
    ("2501.00003", "Neural machine translation survey", "Translation between languages."),
]


@pytest.fixture
def store() -> PaperStore:
    s = PaperStore(":memory:")
    with s.transaction():
        for pid, title, abstract in PAPERS:
            s.upsert_paper(make_paper(arxiv_id=pid, title=title, abstract=abstract), ["ser"])
    return s


@pytest.fixture
def index() -> PaperIndex:
    idx = PaperIndex(QdrantClient(":memory:"), "test", FakeEmbedder.dim)
    idx.ensure_collection()
    return idx


def test_point_id_is_stable_uuid() -> None:
    assert point_id("2501.00001") == point_id("2501.00001")
    assert point_id("2501.00001") != point_id("2501.00002")


def test_paper_text() -> None:
    assert paper_text(" T ", " A \n") == "T\n\nA"


def test_index_pending_indexes_all_and_clears_flags(store: PaperStore, index: PaperIndex) -> None:
    stats = index_pending(store, index, FakeEmbedder(), chunk=2)
    assert (stats.indexed, stats.removed) == (3, 0)
    assert index.count() == 3
    assert store.stats()["needs_reindex"] == 0
    # 沒有待索引時不做事
    emb = FakeEmbedder()
    assert index_pending(store, index, emb).indexed == 0
    assert emb.calls == 0


def test_index_respects_limit(store: PaperStore, index: PaperIndex) -> None:
    assert index_pending(store, index, FakeEmbedder(), chunk=2, limit=1).indexed == 1
    assert store.stats()["needs_reindex"] == 2


def test_updated_paper_is_reindexed_and_deleted_removed(
    store: PaperStore, index: PaperIndex
) -> None:
    index_pending(store, index, FakeEmbedder())
    with store.transaction():
        store.upsert_paper(make_paper(arxiv_id="2501.00003", versions=2, title="New title"))
        store.mark_deleted(DeletedRecord(arxiv_id="2501.00002", oai_datestamp="2026-12-01"))
    stats = index_pending(store, index, FakeEmbedder())
    assert (stats.indexed, stats.removed) == (1, 1)
    assert index.count() == 2


def test_payload_contains_metadata(store: PaperStore, index: PaperIndex) -> None:
    index_pending(store, index, FakeEmbedder())
    pts, _ = index.client.scroll("test", limit=10, with_payload=True)
    payload = {p.payload["arxiv_id"]: p.payload for p in pts}
    assert payload["2501.00001"]["tags"] == ["ser"]
    assert payload["2501.00001"]["first_submitted"] == "2025-01-01"
    assert payload["2501.00001"]["categories"] == ["cs.CL", "eess.AS"]


@pytest.mark.parametrize("mode", list(SearchMode))
def test_search_modes_find_matching_paper(
    store: PaperStore, index: PaperIndex, mode: SearchMode
) -> None:
    index_pending(store, index, FakeEmbedder())
    retriever = Retriever(FakeEmbedder(), index, store, prefetch_k=10)
    results = retriever.search("dense retrieval reranking", mode, k=2)
    assert results[0].arxiv_id == "2501.00002"
    assert results[0].rank == 1
    assert results[0].title.startswith("Retrieval augmented")
    assert results[0].authors == ("A. Author", "B. Author")


@pytest.mark.parametrize("mode", list(SearchMode))
def test_search_exclude_removes_papers(
    store: PaperStore, index: PaperIndex, mode: SearchMode
) -> None:
    index_pending(store, index, FakeEmbedder())
    retriever = Retriever(FakeEmbedder(), index, store, prefetch_k=10)
    hits = retriever.search_ids("dense retrieval speech", mode, 3, exclude={"2501.00002"})
    ids = [p for p, _ in hits]
    assert "2501.00002" not in ids
    assert ids  # 其他論文仍會回傳


class FakeReranker:
    """分數 = 查詢詞出現在文件中的比例，最後一個詞權重加倍（用來製造與第一階段不同的排序）。"""

    name = "fake-reranker"

    def __init__(self) -> None:
        self.seen: list[int] = []

    def score(self, query: str, docs: Sequence[str]) -> list[float]:
        self.seen.append(len(docs))
        words = re.findall(r"[a-z]+", query.lower())
        out = []
        for d in docs:
            text = d.lower()
            out.append(
                sum((2 if i == len(words) - 1 else 1) for i, w in enumerate(words) if w in text)
            )
        return out


def test_rerank_reorders_candidates(store: PaperStore, index: PaperIndex) -> None:
    index_pending(store, index, FakeEmbedder())
    rr = FakeReranker()
    retriever = Retriever(
        FakeEmbedder(), index, store, prefetch_k=10, reranker=rr, rerank_candidates=3
    )
    # 第一階段只取 k=1 時，rerank 仍會從 3 篇候選中挑；最後一個詞 translation 權重最高
    hits = retriever.search_ids("retrieval translation", SearchMode.DENSE, 1, rerank=True)
    assert hits[0][0] == "2501.00003"
    assert rr.seen == [3]
    results = retriever.search("retrieval translation", SearchMode.HYBRID, 2, rerank=True)
    assert [r.rank for r in results] == [1, 2]
    assert results[0].arxiv_id == "2501.00003"


def test_rerank_without_reranker_errors(store: PaperStore, index: PaperIndex) -> None:
    index_pending(store, index, FakeEmbedder())
    with pytest.raises(RuntimeError, match="reranker"):
        Retriever(FakeEmbedder(), index, store).search_ids("x", SearchMode.DENSE, 1, rerank=True)


def test_rrf_fuse_scores_and_deterministic_ties() -> None:
    a = [Hit("x", 0.9), Hit("y", 0.8)]
    b = [Hit("y", 5.0), Hit("z", 4.0)]
    fused = rrf_fuse([a, b], k=3, rrf_k=60)
    assert [h.arxiv_id for h in fused] == ["y", "x", "z"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    # 同分（x 在 a 第 1、z 在 b 第 1）：依第一個清單優先，結果固定
    tie = rrf_fuse([[Hit("x", 1)], [Hit("z", 1)]], k=2)
    assert [h.arxiv_id for h in tie] == ["x", "z"]
    assert rrf_fuse([[Hit("x", 1)], [Hit("z", 1)]], k=1)[0].arxiv_id == "x"


def test_retrieval_spec_parse() -> None:
    assert RetrievalSpec.parse("hybrid") == RetrievalSpec(SearchMode.HYBRID, False)
    assert RetrievalSpec.parse("dense+rerank") == RetrievalSpec(SearchMode.DENSE, True)
    assert str(RetrievalSpec(SearchMode.SPARSE, True)) == "sparse+rerank"
    assert "hybrid+rerank" in all_spec_names()
    with pytest.raises(ValueError, match="未知"):
        RetrievalSpec.parse("bm25")


def test_ids_added_after(store: PaperStore) -> None:
    today = datetime.now(UTC).date()
    assert store.ids_added_after(today) == set()
    assert store.ids_added_after(today - timedelta(days=1)) == {p for p, _, _ in PAPERS}
    assert store.count_added_through(today) == 3
    assert store.count_added_through(today - timedelta(days=1)) == 0


def test_dimension_mismatch_is_reported(index: PaperIndex) -> None:
    other = PaperIndex(index.client, "test", dim=8)
    with pytest.raises(RuntimeError, match="維度"):
        other.ensure_collection()


def test_recreate_collection(store: PaperStore, index: PaperIndex) -> None:
    index_pending(store, index, FakeEmbedder())
    index.ensure_collection(recreate=True)
    assert index.count() == 0

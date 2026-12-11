"""把 SQLite 中 needs_reindex=1 的論文向量化並寫入 Qdrant（增量、可中斷續跑）。

順序是「先寫 Qdrant、再清 SQLite 旗標」：中途中斷時，已寫入但未清旗標的論文下次會重寫一次
（point id 固定，覆蓋即可），不會漏掉。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from paper_radar.index.embedder import Embedder, paper_text
from paper_radar.index.store import IndexDoc, PaperIndex
from paper_radar.storage.db import PaperStore

log = logging.getLogger(__name__)


@dataclass
class IndexStats:
    indexed: int = 0
    removed: int = 0
    seconds: float = 0.0


def index_pending(
    store: PaperStore,
    index: PaperIndex,
    embedder: Embedder,
    chunk: int = 256,
    limit: int | None = None,
    progress: Callable[[IndexStats], None] | None = None,
) -> IndexStats:
    stats = IndexStats()
    start = time.monotonic()
    while limit is None or stats.indexed + stats.removed < limit:
        n = chunk if limit is None else min(chunk, limit - stats.indexed - stats.removed)
        rows = store.pending_index_batch(n)
        if not rows:
            break
        live = [r for r in rows if not r["deleted"]]
        gone = [r["arxiv_id"] for r in rows if r["deleted"]]
        docs = [
            IndexDoc(
                arxiv_id=r["arxiv_id"],
                payload={
                    "title": r["title"],
                    "first_submitted": r["first_submitted"][:10],
                    "primary_category": r["primary_category"],
                    "categories": r["categories"].split(),
                    "tags": (r["tags"] or "").split(),
                },
            )
            for r in live
        ]
        embeddings = embedder.embed([paper_text(r["title"], r["abstract"]) for r in live])
        index.upsert(docs, embeddings)
        index.delete(gone)
        store.mark_indexed([r["arxiv_id"] for r in rows])
        stats.indexed += len(live)
        stats.removed += len(gone)
        stats.seconds = time.monotonic() - start
        if progress:
            progress(stats)
    stats.seconds = time.monotonic() - start
    return stats

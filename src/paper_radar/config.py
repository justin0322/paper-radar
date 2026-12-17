"""設定載入：config.yaml（可 commit 的專案設定）＋環境變數／.env（本機路徑與服務位址）。"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ARXIV_MIN_INTERVAL_S = 3.0


class ArxivConfig(BaseModel):
    oai_base_url: str = "https://oaipmh.arxiv.org/oai"
    sets: list[str] = Field(default_factory=lambda: ["eess:eess:AS", "cs:cs:SD", "cs:cs:CL"])
    categories: list[str] = Field(default_factory=lambda: ["eess.AS", "cs.SD", "cs.CL"])
    min_request_interval_s: float = ARXIV_MIN_INTERVAL_S
    max_retries: int = Field(default=6, ge=0)
    timeout_s: float = Field(default=180, gt=0)
    user_agent: str = "paper-radar/0.1 (personal research tool)"
    backfill_start: date = date(2024, 1, 1)

    @field_validator("min_request_interval_s")
    @classmethod
    def _respect_arxiv_policy(cls, v: float) -> float:
        if v < ARXIV_MIN_INTERVAL_S:
            raise ValueError(
                f"min_request_interval_s={v} 違反 arXiv 規範（至少 {ARXIV_MIN_INTERVAL_S} 秒）"
            )
        return v


class EmbeddingConfig(BaseModel):
    model: str = "BAAI/bge-m3"
    batch_size: int = Field(default=32, gt=0)
    max_length: int = Field(default=512, gt=0)  # 標題＋摘要幾乎都在 512 token 內
    fp16: bool = True


class IndexConfig(BaseModel):
    collection: str = "papers_bge_m3"
    upsert_chunk: int = Field(default=256, gt=0)  # 每次從 SQLite 取多少篇向量化並寫入


class RetrievalConfig(BaseModel):
    top_k: int = Field(default=10, gt=0)
    prefetch_k: int = Field(default=100, gt=0)  # hybrid：dense、sparse 各取多少筆再做 RRF


class RerankConfig(BaseModel):
    model: str = "BAAI/bge-reranker-v2-m3"
    candidates: int = Field(default=50, gt=0)  # 第一階段檢索取幾篇送進 reranker
    batch_size: int = Field(default=16, gt=0)
    max_length: int = Field(default=512, gt=0)
    fp16: bool = True


class QAConfig(BaseModel):
    model: str = "qwen3:8b"
    retrieval: str = "hybrid+rerank"  # 問答用的檢索方式：dense | sparse | hybrid，可加 +rerank
    context_k: int = Field(default=6, gt=0)  # 送進 LLM 的論文篇數
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = Field(default=8192, gt=0)
    timeout_s: float = Field(default=300, gt=0)
    prompt_version: Literal["v1", "v2"] = "v2"  # 見 qa.py 的 PROMPTS
    translate_query: bool = True  # 中文問題先由 LLM 翻成英文再檢索
    context_authors: bool = False  # 參考論文附上作者；驗證題沒有改善，預設關閉


class DigestConfig(BaseModel):
    tags: list[str] = Field(default_factory=list)  # 只收這些關鍵字標記；空的表示 keywords 全部
    max_papers: int = Field(default=60, gt=0)  # 每天最多摘要幾篇（每篇呼叫一次 LLM）


class EvaluationConfig(BaseModel):
    # 語料快照：只用這天（含，UTC）以前入庫的論文評估；None 表示用整個索引。
    # 資料庫每天增長，固定快照才能讓不同時間跑的評估結果互相比較。
    corpus_cutoff: date | None = None


class ProjectConfig(BaseModel):
    """config.yaml 的內容。"""

    arxiv: ArxivConfig = Field(default_factory=ArxivConfig)
    keywords: dict[str, list[str]] = Field(default_factory=dict)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)
    qa: QAConfig = Field(default_factory=QAConfig)
    digest: DigestConfig = Field(default_factory=DigestConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)


class Settings(BaseSettings):
    """環境變數（前綴 PAPER_RADAR_），也會讀 .env。"""

    model_config = SettingsConfigDict(
        env_prefix="PAPER_RADAR_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    data_dir: Path = Path("data")
    db_path: Path | None = None
    config_path: Path = Path("config.yaml")
    qdrant_url: str = "http://localhost:6333"
    ollama_url: str = "http://localhost:11434"

    @property
    def resolved_db_path(self) -> Path:
        return self.db_path if self.db_path is not None else self.data_dir / "paper_radar.sqlite"


def load_project_config(path: Path) -> ProjectConfig:
    if not path.exists():
        raise FileNotFoundError(f"找不到設定檔：{path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ProjectConfig.model_validate(raw)

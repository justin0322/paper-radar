# paper-radar

[![CI](https://github.com/justin0322/paper-radar/actions/workflows/ci.yml/badge.svg)](https://github.com/justin0322/paper-radar/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

> **English summary** — paper-radar is a fully local research assistant that tracks new arXiv papers
> in speech / speech emotion recognition (eess.AS, cs.SD, cs.CL). It harvests metadata daily via
> OAI-PMH into SQLite, and is being extended with bge-m3 hybrid retrieval (Qdrant) and a local LLM
> (Ollama) that answers in Chinese or English, cites arXiv IDs for every claim, and refuses when
> there is no supporting evidence. Retrieval quality is evaluated on a human-reviewed bilingual
> question set (Recall@k, MRR, nDCG, citation and refusal correctness). No paid APIs.
> **Status:** data pipeline and evaluation set are done; retrieval and QA are in progress.

追蹤 arXiv 語音／語音情緒辨識新論文的本機問答助理。目標是：用中文提問、回答的每個說法附 arXiv 編號、
找不到佐證就拒答。全部在本機執行（Ollama + Qdrant），不需要付費 API。

> 開發中。目前完成：**資料管線**（OAI-PMH 抓取、SQLite 去重與版本更新、回補、每日增量）與**評估題庫**（30 組中英對照題）；檢索與問答進行中。

## 架構（目前）

```
arXiv OAI-PMH (arXivRaw)
   │  ≥3 秒間隔、503 Retry-After、指數退避、resumptionToken 翻頁
   ▼
parser ──► 類別過濾 (eess.AS / cs.SD / cs.CL) ──► 關鍵字標記（只標記不丟棄）
   ▼
SQLite：papers / paper_versions / paper_tags / harvest_windows（checkpoint）
   │  arXiv id 去重；新版本或 metadata 改變 → needs_reindex=1
   ▼
（開發中）bge-m3 dense+sparse → Qdrant 混合檢索 → Ollama 生成（附出處、拒答）
```

## 需求

- Windows 11 + WSL2（Ubuntu 24.04），或原生 Linux
- NVIDIA GPU（RTX 50 系列需 CUDA ≥ 12.8 的 PyTorch；檢索階段才用到）
- Docker Engine + NVIDIA Container Toolkit、[uv](https://docs.astral.sh/uv/)

WSL 環境可用 `scripts/setup/install_wsl_tools.sh` 安裝，`scripts/setup/check_env.sh` 檢查（含 PyTorch + CUDA）。

## 快速開始

```bash
git clone https://github.com/justin0322/paper-radar.git && cd paper-radar
uv sync                         # 安裝相依套件
docker compose up -d            # 啟動 Qdrant 與 Ollama（GPU）
uv run paper-radar check-env    # 檢查 GPU、Qdrant、Ollama、SQLite
```

所有設定都有預設值，不需要 `.env`；要改資料目錄或服務位址時，再參考 `.env.example` 建立 `.env`。
下載大型 wheel（如 PyTorch）時若 `pypi.nvidia.com` 逾時，可加長 uv 的逾時：`UV_HTTP_TIMEOUT=300 uv sync`。

## 資料管線指令

```bash
# 回補：預設從 config.yaml 的 backfill_start（2024-01-01）抓到今天，按月切窗。
# 中斷後重跑會跳過已完成的窗。
uv run paper-radar backfill
uv run paper-radar backfill --since 2026-11-01 --set cs:cs:SD   # 只抓部分

# 每日增量：從各 set 上次抓到的日期抓到今天（需先回補過）
uv run paper-radar fetch-daily

# 改了 config.yaml 的關鍵字後重新標記（不重抓）
uv run paper-radar retag

# 統計：總數、類別、關鍵字、每月投稿數
uv run paper-radar stats
```

### 每日排程（Windows + WSL）

WSL 閒置時會自動關機，所以由 Windows 工作排程器每天叫醒 WSL 執行 `scripts/fetch_daily.sh`
（log：`data/logs/fetch-daily-YYYY-MM.log`）。只在登入時執行、不需系統管理員權限；錯過時間會在下次登入後補跑。

```powershell
# 註冊（預設每天 09:00）；-Time 10:30 可改時間，-Unregister 移除
powershell -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu-24.04\home\<user>\projects\paper-radar\deploy\windows\register_daily_task.ps1
```

arXiv 約在台灣時間 09:00 公告新論文，OAI-PMH 可能稍晚才更新；增量每次會從上次抓到的日期（含當天）
重抓，所以當天沒趕上的紀錄隔天會補到。原生 Linux 可直接用 cron 執行 `scripts/fetch_daily.sh`。

### 設計說明

- **為什麼用 OAI-PMH 而不是 arXiv search API**：arXiv 建議大量抓 metadata 用 OAI-PMH；
  search API 深翻頁不穩定；`arXivRaw` 格式附完整版本歷史，可直接判斷新版本。
- **datestamp ≠ 投稿日**：OAI-PMH 依 metadata 最後異動日篩選，舊論文改版也會被抓到。
  投稿日以 v1 日期（`first_submitted`）為準。
- **全部入庫、關鍵字只標記**：調整關鍵字不必重抓，評估時也不會把「被過濾掉」誤算成「檢索失敗」。
- **一個窗一個 transaction**：窗失敗就整窗回滾、不寫 checkpoint，重跑時重抓該窗；upsert 冪等。

## 開發

```bash
uv run pytest                  # 單元測試（不連網路）
uv run ruff check . && uv run ruff format --check .
```

設計原則、架構決策與實測紀錄見 [docs/design-notes.md](docs/design-notes.md)。

## 路線圖

- [x] 資料管線：OAI-PMH 回補與每日增量、SQLite 去重與版本追蹤、手動加入論文
- [x] 評估題庫：30 組中英對照題（含拒答題、多篇相關題），人工審核後才納入評估
- [ ] 檢索與問答：bge-m3 dense+sparse 向量化、Qdrant 混合檢索、Ollama 生成（附出處、拒答）、簡易介面
- [ ] Rerank 與完整評估：Recall@k / MRR / nDCG、引用正確率、拒答正確率；比較 dense / sparse / hybrid / hybrid+rerank 與中英提問；bootstrap CI + Wilcoxon
- [x] GitHub Actions CI：每次 push 執行 ruff 與離線單元測試（Python 3.11／3.12）
- [ ] Agent 工具、MCP server、新論文摘要

## 資料使用

只使用 arXiv metadata 與摘要（arXiv metadata 以 CC0 釋出），不下載、不重新散布 PDF。
程式碼以 [MIT License](LICENSE) 釋出。
請求間隔遵守 arXiv 規範（≥ 3 秒）。

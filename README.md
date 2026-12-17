# paper-radar

[![CI](https://github.com/justin0322/paper-radar/actions/workflows/ci.yml/badge.svg)](https://github.com/justin0322/paper-radar/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

> **English summary** — paper-radar is a fully local research assistant that tracks new arXiv papers
> in speech / speech emotion recognition (eess.AS, cs.SD, cs.CL). It harvests metadata daily via
> OAI-PMH into SQLite, indexes title + abstract with bge-m3 dense + sparse vectors in Qdrant
> (dense / sparse / hybrid RRF retrieval) with a bge-reranker-v2-m3 cross-encoder on top, and
> answers questions in Chinese or English with a local LLM (Ollama) that cites arXiv IDs for every
> claim and refuses when there is no supporting evidence. Retrieval quality is evaluated on a
> human-reviewed bilingual question set (Recall@k, MRR, nDCG with bootstrap CIs and
> Holm-corrected Wilcoxon tests): hybrid + rerank reaches nDCG@10 0.938 vs 0.820 for dense alone.
> End-to-end QA is scored from the same labels without an LLM judge: 92.3% of answerable questions
> are answered with a citation to a labeled relevant paper, all 8 unanswerable questions are
> refused, and no answer cites a paper outside the retrieved context. No paid APIs.
> A local Gradio web UI offers QA with linked citations, retrieval-only search and a feed of the
> latest papers by keyword tag. A daily job harvests new papers, updates the index and writes a
> Markdown digest of keyword-matched papers summarized by the local LLM. An MCP server exposes
> search, cited QA, paper lookup, latest papers and digests as read-only tools for MCP clients.
> **Status:** data pipeline, evaluation set, retrieval + rerank, QA (CLI, web UI and MCP), QA
> evaluation and the daily digest are done.

追蹤 arXiv 語音／語音情緒辨識新論文的本機問答助理：用中文或英文提問，回答的每個說法附 arXiv 編號，
找不到佐證就拒答。全部在本機執行（Ollama + Qdrant），不需要付費 API。

> 目前完成：**資料管線**、**評估題庫**（30 組中英對照題）、**向量檢索＋rerank**、
> **問答**（CLI、網頁介面與 MCP server，附出處、拒答、引用檢查）、**問答評估**與**每日新論文摘要**。

![網頁介面：問答分頁，回答附 arXiv 出處，★ 為回答有引用的參考論文](docs/images/web-ui.jpg)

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
bge-m3（標題＋摘要）──► Qdrant：dense（1024 維，cosine）＋ sparse（lexical weights）
   │  增量索引：只處理 needs_reindex=1 的論文；已刪除的論文從索引移除
   ▼
檢索：dense ／ sparse ／ hybrid（兩路各取 100 筆，Reciprocal Rank Fusion，k = 60）
   ▼
rerank：bge-reranker-v2-m3（cross-encoder）對前 50 篇重新排序
   ▼
Ollama（qwen3:8b，temperature 0、固定 seed）只根據前 6 篇摘要回答
   │  每句附 [arXiv:編號]；證據不足 → 以固定標記拒答
   ▼
引用檢查：標出未附出處的回答、引用了檢索結果以外編號的回答
   ▼
介面：CLI（search / ask）、Gradio 網頁（問答、檢索、最新論文）、MCP server（6 個唯讀工具）

每日排程：fetch-daily → index（增量）→ digest（當天入庫、符合關鍵字的論文，LLM 依摘要寫重點）
```

## 需求

- Windows 11 + WSL2（Ubuntu 24.04），或原生 Linux
- NVIDIA GPU：向量化與 LLM 用（RTX 5060 Ti 16GB 上，bge-m3 約 1.6 GB、qwen3:8b Q4 約 6 GB）
- Docker Engine + NVIDIA Container Toolkit、[uv](https://docs.astral.sh/uv/)

WSL 環境可用 `scripts/setup/install_wsl_tools.sh` 安裝，`scripts/setup/check_env.sh` 檢查（含 PyTorch + CUDA）。

## 快速開始

```bash
git clone https://github.com/justin0322/paper-radar.git && cd paper-radar
uv sync --extra embed           # 安裝相依套件（含 PyTorch CUDA 12.8 與 bge-m3）
docker compose up -d            # 啟動 Qdrant 與 Ollama（GPU）
docker compose exec ollama ollama pull qwen3:8b
uv run paper-radar check-env    # 檢查 GPU、Qdrant、Ollama、SQLite
```

只跑資料管線或單元測試時，`uv sync`（不加 `--extra embed`）即可，不必下載數 GB 的 PyTorch。
所有設定都有預設值，不需要 `.env`；要改資料目錄或服務位址時，再參考 `.env.example` 建立 `.env`。
下載大型 wheel（如 PyTorch）時若 `pypi.nvidia.com` 逾時，可加長 uv 的逾時：`UV_HTTP_TIMEOUT=300 uv sync --extra embed`。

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

`scripts/daily.sh` 依序執行三步（log：`data/logs/daily-YYYY-MM.log`）：

1. `fetch-daily`：增量抓取
2. `index`：把新增或更新的論文寫進向量索引
3. `digest`：產生新論文摘要 `data/digests/YYYY-MM-DD.md`

索引與摘要需要 Qdrant 與 Ollama：容器沒在跑時腳本會先啟動，做完再停掉，維持原本的狀態；
某一步失敗不會擋住後面的步驟。只想抓取時用 `scripts/daily.sh --fetch-only`。

WSL 閒置時會自動關機，所以由 Windows 工作排程器每天叫醒 WSL 執行這支腳本。
只在登入時執行、不需系統管理員權限；錯過時間會在下次登入後補跑。

```powershell
# 註冊（預設每天 09:00）；-Time 10:30 可改時間，-Unregister 移除
powershell -ExecutionPolicy Bypass -File \\wsl.localhost\Ubuntu-24.04\home\<user>\projects\paper-radar\deploy\windows\register_daily_task.ps1
```

arXiv 約在台灣時間 09:00 公告新論文，OAI-PMH 可能稍晚才更新；增量每次會從上次抓到的日期（含當天）
重抓，所以當天沒趕上的紀錄隔天會補到。原生 Linux 可直接用 cron 執行 `scripts/daily.sh`。
（舊的 `scripts/fetch_daily.sh` 保留為相容入口，會轉給 `daily.sh`。）

### 新論文摘要

```bash
uv run paper-radar digest                    # 今天（UTC）入庫的論文
uv run paper-radar digest --date 2026-12-16  # 指定入庫日
```

- 只收帶關鍵字標記的論文（`config.yaml` 的 `digest.tags`，預設全部標記），依標記分組，每天最多 60 篇。
- 每篇由本機 LLM 只根據 arXiv 摘要寫 2–3 句繁體中文重點（問題、方法、主要結果），附連結、作者與分類。
- 作者名中的 LaTeX 轉成 Unicode（例如 `Bj\"orn` → Björn）。
- 輸出放在 `data/`，不會提交到 git。8B 模型偶爾會寫錯細節，檔頭會註明以原文為準。

## 檢索與問答指令

```bash
# 向量化並寫入 Qdrant：只處理新增或更新過的論文（8.8 萬篇首次約 11 分鐘，RTX 5060 Ti）
uv run paper-radar index
uv run paper-radar index --rebuild           # 換模型或改設定後全部重建

# 檢索（不經 LLM）：--mode dense | sparse | hybrid，可加 +rerank（預設 hybrid+rerank）
uv run paper-radar search "ASR 錯誤對語音情緒辨識的影響" -k 10
uv run paper-radar search "ASR 錯誤對語音情緒辨識的影響" --mode dense

# 問答：附 arXiv 出處，證據不足時拒答
uv run paper-radar ask "有哪些方法能讓語音情緒辨識不受 ASR 轉錄錯誤影響？"

# 檢索評估：6 種檢索方式 × Recall@k、MRR、nDCG@10（bootstrap 95% CI），
# 模式間與中英提問間 Wilcoxon 檢定（Holm 校正）；語料固定為 config 的快照日
uv run paper-radar eval-retrieval

# 問答評估：拒答正確率、引用正確率、回答語言（只用人工標註計分，不用 LLM 當評審）
uv run paper-radar eval-qa
```

## 網頁介面

```bash
uv sync --extra embed --extra web
uv run paper-radar serve          # http://127.0.0.1:7860，預設只開放本機
```

- **問答**：回答中的 arXiv 編號可直接點開；參考論文以 ★ 標出回答有引用的篇章，點標題展開摘要；拒答與可疑引用會另外標示。
- **檢索**：不經 LLM，可切換 6 種檢索方式比較結果。
- **最新論文**：依投稿日列出新論文，可依關鍵字標記（ser、speech_llm 等）篩選。

GPU 模型與 SQLite 連線不是 thread-safe，所有請求依序處理；Gradio 的使用統計已關閉。

## MCP server

讓支援 [Model Context Protocol](https://modelcontextprotocol.io) 的 client（Claude Desktop、Claude Code、
其他 agent）直接查本機論文庫。使用 stdio 傳輸，只在本機執行，所有工具都是唯讀的。

```bash
uv sync --extra embed --extra mcp
uv run paper-radar mcp
```

| 工具 | 用途 | 需要 |
|---|---|---|
| `search_papers` | 檢索論文（不經 LLM），回傳標題、分數、摘要與連結；可選檢索方式 | Qdrant |
| `ask_papers` | 本機 LLM 依摘要回答並附 arXiv 編號；回傳引用、可疑引用與參考論文 | Qdrant、Ollama |
| `get_paper` | 依 arXiv 編號或網址取得單篇 metadata 與摘要 | SQLite |
| `recent_papers` | 依投稿日列出新論文，可依關鍵字標記篩選 | SQLite |
| `list_tags` | 列出關鍵字標記與關鍵字 | — |
| `get_digest` | 取得每日新論文摘要（Markdown） | — |

- 向量模型與 reranker 在第一次檢索時才載入（約 10 秒），只查 SQLite 的工具不必等。
- 參數錯誤、找不到論文或服務沒開時，錯誤訊息會回給 client（`is_error`），不會讓 server 中斷。

Windows 上的 MCP client 透過 WSL 啟動，設定範例（Claude Desktop 的 `claude_desktop_config.json`）：

```json
{
  "mcpServers": {
    "paper-radar": {
      "command": "wsl.exe",
      "args": ["-d", "Ubuntu-24.04", "--", "bash", "-lc",
               "cd ~/projects/paper-radar && uv run --extra embed --extra mcp paper-radar mcp"]
    }
  }
}
```

用到 `search_papers`、`ask_papers` 時需要先 `docker compose start`。

## 目前評估結果

檢索（88,142 篇語料快照、52 題中英對照可回答題，參數皆未依題庫調整）：

| 檢索方式 | nDCG@10 全部 [95% CI] | 中文提問 | 英文提問 | Recall@1 |
|---|---|---|---|---|
| dense | 0.820 [0.738, 0.894] | 0.777 | 0.862 | 0.707 |
| sparse | 0.603 [0.481, 0.722] | 0.275 | 0.931 | 0.524 |
| hybrid（RRF） | 0.737 [0.637, 0.830] | 0.582 | 0.892 | 0.611 |
| dense + rerank | 0.909 [0.843, 0.966] | 0.902 | 0.916 | 0.865 |
| hybrid + rerank | 0.938 [0.884, 0.980] | 0.902 | 0.973 | 0.885 |
| **hybrid + rerank，中文先翻譯（預設）** | **0.961 [0.924, 0.990]** | **0.948** | 0.973 | 0.904 |

- sparse 對中文提問幾乎失效（字詞對不上英文摘要），使 hybrid 在中文題反而不如 dense。
- cross-encoder rerank 修正了這個問題：hybrid + rerank 顯著優於 dense 與 hybrid（Holm 校正後 p < 0.02），
  中英差距也不再顯著。
- 中文問題先由 LLM 翻成英文再檢索（依驗證題選定）：sparse 中文題從 0.275 升到 0.908，加上翻譯後 6 種檢索方式的中英差距都不顯著。

完整數字、檢定與分析見 [eval/reports/retrieval-rerank-2026-12-11.md](eval/reports/retrieval-rerank-2026-12-11.md)。

問答（hybrid + rerank 前 6 篇 → qwen3:8b，prompt v2、中文先翻譯；60 題，含 8 題資料庫中沒有佐證的題目）：

| 指標 | 全部 [95% CI] | 中文提問 | 英文提問 |
|---|---|---|---|
| 有回答且引用到標註的相關論文（grounded） | 0.923 [0.846, 0.981] | 0.846 | 1.000 |
| 不可回答題正確拒答 | 1.000（8/8） | 1.000 | 1.000 |
| 可回答題誤拒 | 0.077（4/52） | 0.154 | 0.000 |
| 引用了參考論文以外的編號 | 0.000（0/48） | 0.000 | 0.000 |
| 引用中屬於相關論文的比例 | 0.934 [0.882, 0.979] | 0.909 | 0.955 |
| 用問題的語言回答 | 1.000（60/60） | 1.000 | 1.000 |

- 沒有捏造出處；錯誤都是「該答卻拒答」，沒有「該拒答卻編答案」。
- prompt 與翻譯只依**另一組驗證題**（13 組）調整：驗證題的 grounded 從 0.60 升到 0.80。
  但在測試題上 grounded 沒有變化，只有回答語言從 0.933 改善到 1.000。主要弱點仍是中文提問：3 題相關論文排第 1 仍被拒答。

完整分析見 [eval/reports/qa-2026-12-11.md](eval/reports/qa-2026-12-11.md)（初版）與
[eval/reports/qa-prompt-v2-2026-12-17.md](eval/reports/qa-prompt-v2-2026-12-17.md)（改進過程與驗證／測試對照）；
參考論文附上作者的實驗見 [eval/reports/qa-authors-2026-12-17.md](eval/reports/qa-authors-2026-12-17.md)（沒有改善，預設關閉）。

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
- [x] 檢索與問答：bge-m3 dense+sparse 增量向量化、Qdrant dense／sparse／hybrid 檢索、Ollama 問答（附出處、拒答、引用檢查）、檢索評估
- [x] Rerank：bge-reranker-v2-m3，6 種檢索方式比較（含中英提問、Holm 校正）
- [x] 問答評估：拒答正確率、引用正確率、回答語言，中英提問比較
- [x] 以獨立驗證題調整 prompt 與中文查詢翻譯，測試題只用來報告最終結果
- [x] 網頁介面：Gradio（問答、檢索、最新論文）
- [x] GitHub Actions CI：每次 push 執行 ruff 與離線單元測試（Python 3.11／3.12）
- [x] 每日排程：抓取、增量索引、新論文摘要
- [x] MCP server：檢索、問答、查詢單篇、最新論文、每日摘要（唯讀工具）
- [ ] 本機 agent：由本機 LLM 自行規劃並呼叫上述工具

## 資料使用

只使用 arXiv metadata 與摘要（arXiv metadata 以 CC0 釋出），不下載、不重新散布 PDF。
程式碼以 [MIT License](LICENSE) 釋出。
請求間隔遵守 arXiv 規範（≥ 3 秒）。

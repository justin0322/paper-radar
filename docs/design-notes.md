# 設計筆記

記錄 paper-radar 的設計原則、架構決策與實測結果。決策有變更時更新本檔並附日期。

## 設計原則

- **評估可重現**：所有評估數字都必須實際執行產生；固定隨機種子；標準答案（`relevant_ids`、`key_points`）經人工審核才標為 `confirmed`，評估只使用 confirmed 題目。
- **回答必須有出處**：每個說法附 arXiv 編號；檢索不到佐證時明確拒答，不憑模型記憶作答。
- **遵守 arXiv 使用規範**：請求間隔 ≥ 3 秒（`ArxivConfig` 會拒絕更小的值）；只使用 metadata 與摘要；不下載、不重新散布 PDF。
- **全部本機執行**：embedding、向量資料庫、LLM 都跑在本機（Qdrant + Ollama），不依賴付費 API。
- **設定與程式分離**：專案設定放 `config.yaml`，本機設定放 `.env`（不進 git），程式中不寫死金鑰或路徑。

## 架構決策

| 日期 | 決策 | 理由 |
|---|---|---|
| 2026-12-04 | 抓取用 **OAI-PMH**（`https://oaipmh.arxiv.org/oai`，`metadataPrefix=arXivRaw`），不用 search API | arXiv 建議大量 metadata 用 OAI-PMH；search API 深翻頁不穩；`arXivRaw` 含完整版本歷史 |
| 2026-12-04 | set 用類別層級：`eess:eess:AS`、`cs:cs:SD`、`cs:cs:CL` | 已用 ListSets 確認存在，可避免抓整個 cs |
| 2026-12-04 | 回補從 **2024-01-01** 起，按月切窗、每窗完成即存 checkpoint，可中斷續跑 | 涵蓋近三年研究；長時間抓取中斷時不必從頭來 |
| 2026-12-04 | 三個分類**全部入庫**，關鍵字只做標記（`paper_tags`），改關鍵字用 `retag` | 調關鍵字不用重抓；避免評估時把「過濾失敗」誤算成「檢索失敗」 |
| 2026-12-04 | SQLite 主鍵為不含版本號的 arXiv id；版本變大或 metadata 改變 → `needs_reindex=1` | 去重，且新版本只重新處理有變動的論文 |
| 2026-12-04 | 一個時間窗一個 transaction；upsert 冪等 | 窗失敗就整窗回滾、不寫 checkpoint，重跑結果一致 |
| 2026-12-04 | 不在抓取範圍內的論文用 `paper-radar add` 以 GetRecord 單篇加入，記在 `manual_papers` | 評估題目引用的論文可能在其他分類或更早年份 |
| 2026-12-04 | 每日增量由 **Windows 工作排程器**呼叫 `wsl ... scripts/fetch_daily.sh` | WSL 閒置會關機，WSL 內的 cron 不可靠；`.ps1` 須存成 UTF-8 with BOM，否則 PowerShell 5.1 讀中文會亂碼 |
| 2026-12-11 | 向量模型用 **bge-m3**，一次產生 dense 與 sparse；同一個 Qdrant collection 存兩種 named vector | 多語模型，中文問題可對英文摘要；同一模型的 sparse 比另外接 BM25 少一套 tokenizer 與索引 |
| 2026-12-11 | 索引文字為「標題＋摘要」，不含作者 | 摘要是唯一取得的內文；作者名稱目前只存在 SQLite |
| 2026-12-11 | hybrid：dense、sparse 各取 100 筆，**在程式端做 RRF（k = 60）**，同分依「第一路名次 → arXiv id」排序 | RRF 只看名次、不需調分數權重，適合當基準。原先用 Qdrant 內建 RRF，實測同分時兩次執行順序可能不同，評估數字不可重現；k 取文獻常用值，沒有依題庫調整 |
| 2026-12-11 | 第二階段 **rerank**：bge-reranker-v2-m3（cross-encoder）對第一階段前 50 篇重排；問答預設 `hybrid+rerank` | 多語 cross-encoder 直接比對問題與摘要，可修正 sparse 對中文提問的雜訊；50 篇在 16GB 顯示卡上每題約 1 秒內 |
| 2026-12-11 | 評估的 36 個 Wilcoxon 檢定以 **Holm-Bonferroni** 校正 | 6 種檢索方式兩兩比較加中英比較，不校正時容易出現偽陽性 |
| 2026-12-11 | 增量索引：先寫 Qdrant、再清 `needs_reindex`；point id 由 arXiv id 產生固定 UUID | 中斷後重跑只會覆蓋，不會漏寫或重複 |
| 2026-12-11 | torch、FlagEmbedding 放在選用相依 `embed`，CI 不安裝 | 單元測試用假 embedder 與 Qdrant 記憶體模式，CI 不需要 GPU 與數 GB 的套件 |
| 2026-12-11 | LLM 用 **qwen3:8b**（Ollama 預設 Q4_K_M），關閉 thinking，temperature 0、固定 seed | 中文能力好、16GB 顯示卡放得下；關閉 thinking 降低延遲，固定參數讓結果可重現 |
| 2026-12-11 | 回答語言在 user 訊息尾端明確指定（依問題是否含中日韓字元） | 實測只在 system prompt 要求「用問題的語言回答」時，英文問題仍會用中文回答 |
| 2026-12-11 | 評估語料固定為**快照**（`evaluation.corpus_cutoff`，只用該日以前入庫的論文），以 Qdrant `must_not has_id` 排除之後入庫者；結果 JSON 記錄快照日、語料篇數、題庫 SHA-256、git commit | 資料庫每天增長，不固定語料時不同天的評估數字無法比較；新論文也可能是題目的新相關文件 |
| 2026-12-11 | 拒答以固定標記 `【無法回答】` 開頭；程式檢查引用是否都在檢索結果內 | 拒答正確率與引用正確率才能自動評估 |
| 2026-12-11 | 問答評估只用人工標註自動計分（拒答、引用是否為相關論文、捏造出處、回答語言），**不用 LLM 當評審**；`key_points` 涵蓋度暫不計分 | 用同一個本機模型評自己的回答有自我評分偏誤；標註可自動比對的部分先做，數字可重現 |
| 2026-12-11 | 中英提問的二元指標用 exact McNemar 檢定 | 成對的 0／1 結果，Wilcoxon 不適用；題數少，用 exact 版本 |
| 2026-12-17 | 另建**驗證題**（`dev.jsonl`，13 組，論文不與測試題重疊）；prompt、檢索設定只依驗證題調整，測試題只報告最終結果 | 直接用測試題調 prompt 會高估效果；實際上驗證題的改善確實沒有完全轉移到測試題 |
| 2026-12-17 | prompt 改為版本化（`qa.prompt_version`），舊版保留在程式中；預設 v2 | 每次修改都能和舊版在同一份題目上比較，評估結果可重現 |
| 2026-12-17 | 中文問題先由同一個 LLM 翻成英文再檢索（`qa.translate_query`），回答仍針對原始中文問題 | 摘要多為英文，sparse 對中文提問幾乎失效；翻譯後中英檢索差距不顯著，代價是中文題多一次 LLM 呼叫（約 0.4 秒） |
| 2026-12-17 | 參考論文可附上作者（`qa.context_authors`），**預設關閉** | 驗證題 grounded 0.80 → 0.75、測試題不變；指名作者的中文題（李宏毅）對不上英文拼寫（Hung-yi Lee），仍然拒答 |
| 2026-12-16 | 網頁介面用 **Gradio**，放在選用相依 `web`；處理邏輯（`web/backend.py`）不依賴 Gradio | 單人本機工具，不需要另寫前端；邏輯與 UI 分開，CI 不裝 Gradio 也能測試 |
| 2026-12-16 | 網頁請求以同一把鎖依序處理；SQLite 以 `check_same_thread=False` 開啟 | Gradio 在 worker thread 執行處理函式；GPU 模型與 SQLite 連線都不是 thread-safe，單人使用不需要並行 |
| 2026-12-16 | 預設只綁 127.0.0.1，並關閉 Gradio 使用統計（`GRADIO_ANALYTICS_ENABLED=False`） | 不對外開放；Gradio 預設會送使用統計到外部伺服器，與「全部在本機執行」不符 |
| 2026-12-17 | 每日排程改為 `scripts/daily.sh`：抓取 → 增量索引 → 新論文摘要；容器沒在跑時先啟動、做完停掉 | 之前只抓取不索引，新論文要手動 `index` 才查得到；Docker 不一定常駐（GPU 可能要讓給其他程式），所以腳本自己管理容器並恢復原狀 |
| 2026-12-17 | 新論文摘要只收帶關鍵字標記的論文，每篇一次 LLM 呼叫，只根據摘要 | 2026-12-15～17 每天入庫 123–235 篇，帶標記的 19–43 篇；全部摘要太長也太慢（實測 24 篇約 45 秒） |
| 2026-12-17 | MCP server 用官方 Python SDK（`mcp` 2.x 的 `MCPServer`），stdio 傳輸，放在選用相依 `mcp` | 只在本機給 client 使用，不需要開網路埠；stdout 是協定通道，載入模型時把第三方套件的輸出轉到 stderr |
| 2026-12-17 | 工具邏輯放在不依賴 MCP 的 `agent_tools.py`，回傳 JSON 友善的 dict；`mcp_server.py` 只負責註冊 | 之後做本機 agent 可以重用同一組工具；CI 安裝 `mcp`（純 Python、很小），用 in-memory client 測試整個協定 |
| 2026-12-17 | 所有工具標成唯讀；預期中的錯誤轉成 MCP `ToolError` | 錯誤訊息（例如「資料庫沒有這篇」「Qdrant 沒開」）要讓模型看得到；其他例外只回傳通用訊息 |
| 2026-12-17 | SDK 在 worker thread 執行同步工具：SQLite 以 `check_same_thread=False` 開啟，所有呼叫共用一把鎖 | 和網頁介面相同的作法；GPU 模型與 SQLite 連線都不是 thread-safe |
| 2026-12-04 | Docker image 釘版本：`qdrant/qdrant:v1.20.3`、`ollama/ollama:0.40.21`；埠只綁 127.0.0.1 | 可重現、不對外開放 |

## OAI-PMH 實測重點（2026-12-04）

- `datestamp` 是 **metadata 最後異動日**，不是投稿日：舊論文改版或改 metadata 也會出現。以 datestamp ≥ 2024-01-01 回補，結果是「2024 起投稿的論文」的超集合；投稿日以 v1 日期（`first_submitted`）為準。
- 每頁約 1,300 筆；`resumptionToken` 本身已是 URL 編碼字串，原樣或再編碼送回都可以。
- 沒有資料時回 `<error code="noRecordsMatch">`，視為 0 筆，不是錯誤。
- 刪除的紀錄 header 有 `status="deleted"`（`deletedRecord=persistent`）。
- GetRecord 查無此 id 時回 `idDoesNotExist`。

## 第一次回補結果（2026-12-04，datestamp 2024-01-01 ~ 2026-12-04）

- 8 分鐘、151 次請求、0 錯誤；108 個窗全部完成。
- 入庫 87,491 篇（其中 v1 投稿日 ≥ 2024-01-01 的有 82,587 篇；其餘是 2024 後改過 metadata 的舊論文）。
- 各分類篇數：cs.CL 76,534、cs.SD 11,301、eess.AS 10,891（有重疊）。SQLite 約 221 MB。
- 完整性抽查（2024-03，arXiv 官網列表 vs 資料庫）：eess.AS 213 vs 224、cs.SD 171 vs 178、cs.CL 1,644 vs 1,698。差異來自官網以公告日分月、資料庫以 v1 投稿日分月，沒有漏抓跡象。
- 關鍵字命中：multimodal 9,682、retrieval 4,871、llm_agent 3,669、ser 723、speech_llm 396。

## 第一次向量索引（2026-12-11）

- 88,142 篇，bge-m3 fp16、batch 32、max_length 512：約 128 篇／秒，共約 11.5 分鐘（RTX 5060 Ti）；GPU 記憶體約 1.6 GB。

## 檢索評估（2026-12-11）

完整數字與觀察見 [`eval/reports/retrieval-rerank-2026-12-11.md`](../eval/reports/retrieval-rerank-2026-12-11.md)
（較早的[基準報告](../eval/reports/retrieval-baseline-2026-12-11.md)使用 Qdrant 內建 RRF，已被取代）。
重點：nDCG@10 dense 0.820、hybrid 0.737、hybrid+rerank 0.938；sparse 對中文提問只有 0.275，
rerank 修正了這個問題，加上 rerank 後中英差距不再顯著。

## 問答評估（2026-12-11）

完整數字與失敗分析見 [`eval/reports/qa-2026-12-11.md`](../eval/reports/qa-2026-12-11.md)。
重點：grounded 0.923（48/52）、不可回答題 8/8 拒答、捏造出處 0；失敗集中在中文提問的誤拒（3 題）
與英文題拒答說明用了中文（4 題）。連跑兩次指標相同，但 temperature 0＋固定 seed 下仍有 1 題回答文字不同。

## 問答改進（2026-12-17）

完整過程見 [`eval/reports/qa-prompt-v2-2026-12-17.md`](../eval/reports/qa-prompt-v2-2026-12-17.md)。
驗證題 grounded 0.60 升到 0.80；測試題 grounded 不變（0.923），回答語言 0.933 升到 1.000，
hybrid+rerank 中文檢索 nDCG@10 0.902 升到 0.948。中文誤拒的 3 題在測試題上沒有改善。

另試過參考論文附上作者，沒有改善，預設關閉；見 [`eval/reports/qa-authors-2026-12-17.md`](../eval/reports/qa-authors-2026-12-17.md)。

## 評估題庫

- 格式見 [`eval/questions/README.md`](../eval/questions/README.md)。每題中英各一筆（同一 `pair`），用來比較中文與英文提問的檢索差異。
- 題目由 LLM 依資料庫內的論文摘要擬稿，經人工審核後才標為 `confirmed`；`source` 欄位記錄出處。
- 含**拒答題**（`answerable: false`）：問資料庫中確實沒有的論文或資料集，並以全文比對確認所有摘要都沒有提到。用來測系統會不會編造答案。
- 含**多篇相關**的題目，用來測 nDCG。
- 已知限制：逐題人工標註難免漏標（撰寫後續題目時的覆蓋率檢查曾發現兩題漏標並補上）。正式評估時改用 TREC 式 pooling：合併各檢索設定的 top-k 結果，人工判斷相關性。

## 開發環境（2026-12-04 驗證）

- Windows 11 + WSL2 Ubuntu 24.04；repo 放在 WSL 檔案系統（不要放 `/mnt/c`，I/O 很慢）。
- NVIDIA RTX 5060 Ti 16GB（sm_120）。WSL 內不裝 NVIDIA 驅動或 CUDA toolkit。
- RTX 50 系列的 PyTorch 需 CUDA ≥ 12.8 的 wheel（已驗證 `torch 2.11.0+cu128`）。
- 下載大型 wheel 時 `pypi.nvidia.com` 可能逾時，執行時加上 `UV_HTTP_TIMEOUT=300`（uv 不會讀 `.env`，要在 shell 設定）。
- Docker Engine（非 Docker Desktop）+ NVIDIA Container Toolkit；Qdrant 與 Ollama 以 Compose 服務執行。

## 開發慣例

- Python ≥ 3.11，套件管理用 uv，lockfile 要 commit。
- type hints 必寫；`ruff check` 與 `ruff format --check` 要通過。
- 單元測試**不連網路**：HTTP 用 `httpx.MockTransport`，XML 用 `tests/fixtures/` 的真實回應樣本；需要網路的測試標 `@pytest.mark.network`。
- 所有功能由 `paper-radar` CLI（typer）提供。

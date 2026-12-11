# 檢索評估：加入 cross-encoder rerank（2026-12-11）

`uv run paper-radar eval-retrieval` 的實際輸出整理。所有參數都是事先選定的常用值，**沒有用這份題庫調參**。
同一設定連續執行兩次，輸出完全相同。

## 設定

| 項目 | 值 |
|---|---|
| 語料 | 88,142 篇（快照日 2026-12-11，只含這天以前入庫的論文） |
| 索引文字 | 標題＋摘要 |
| 第一階段 | BAAI/bge-m3：dense 1024 維 cosine、sparse lexical weights |
| hybrid | dense、sparse 各取 100 筆，程式端 Reciprocal Rank Fusion（k = 60），同分依固定規則排序 |
| rerank | BAAI/bge-reranker-v2-m3（fp16、max_length 512），對第一階段前 50 篇重新排序 |
| 題目 | 52 題可回答題（26 組中英對照）；4 組拒答題不計入檢索指標 |
| 統計 | bootstrap 95% CI（10,000 次重抽，seed 42）；Wilcoxon signed-rank 雙尾成對檢定，36 個檢定以 Holm-Bonferroni 校正 |

## 結果

| 檢索方式 | lang | Recall@1 | Recall@5 | Recall@10 | MRR@20 | nDCG@10 [95% CI] |
|---|---|---|---|---|---|---|
| dense | all | 0.707 | 0.875 | 0.885 | 0.836 | 0.820 [0.738, 0.894] |
| dense | zh | 0.635 | 0.865 | 0.875 | 0.777 | 0.777 [0.656, 0.888] |
| dense | en | 0.779 | 0.885 | 0.894 | 0.894 | 0.862 [0.750, 0.956] |
| sparse | all | 0.524 | 0.635 | 0.659 | 0.606 | 0.603 [0.481, 0.722] |
| sparse | zh | 0.154 | 0.346 | 0.385 | 0.245 | 0.275 [0.135, 0.424] |
| sparse | en | 0.894 | 0.923 | 0.933 | 0.966 | 0.931 [0.849, 0.994] |
| hybrid | all | 0.611 | 0.793 | 0.832 | 0.737 | 0.737 [0.637, 0.830] |
| hybrid | zh | 0.404 | 0.702 | 0.740 | 0.563 | 0.582 [0.432, 0.727] |
| hybrid | en | 0.817 | 0.885 | 0.923 | 0.911 | 0.892 [0.786, 0.973] |
| dense+rerank | all | 0.865 | 0.894 | 0.894 | 0.962 | 0.909 [0.843, 0.966] |
| dense+rerank | zh | 0.865 | 0.885 | 0.885 | 0.962 | 0.902 [0.807, 0.972] |
| dense+rerank | en | 0.865 | 0.904 | 0.904 | 0.962 | 0.916 [0.815, 0.992] |
| sparse+rerank | all | 0.702 | 0.726 | 0.726 | 0.750 | 0.730 [0.607, 0.843] |
| sparse+rerank | zh | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 [0.308, 0.692] |
| sparse+rerank | en | 0.904 | 0.952 | 0.952 | 1.000 | 0.959 [0.902, 1.000] |
| **hybrid+rerank** | **all** | **0.885** | **0.928** | **0.928** | **0.981** | **0.938 [0.884, 0.980]** |
| hybrid+rerank | zh | 0.865 | 0.885 | 0.885 | 0.962 | 0.902 [0.807, 0.972] |
| hybrid+rerank | en | 0.904 | 0.971 | 0.971 | 1.000 | 0.973 [0.935, 1.000] |

主要檢定（nDCG@10；n 為差值不為 0 的題數；p_holm 為校正後）：

| 比較 | n | p | p_holm |
|---|---|---|---|
| hybrid vs hybrid+rerank | 19 | 0.0001 | 0.0041 |
| dense vs dense+rerank | 12 | 0.0005 | 0.0142 |
| dense vs hybrid+rerank | 15 | 0.0006 | 0.0172 |
| dense+rerank vs hybrid+rerank | 3 | 0.2500 | 1.0000 |
| dense vs hybrid | 16 | 0.0554 | 0.7201 |
| dense：zh vs en | 11 | 0.1455 | 1.0000 |
| hybrid：zh vs en | 16 | 0.0013 | 0.0305 |
| hybrid+rerank：zh vs en | 5 | 0.1250 | 1.0000 |

## 觀察

1. **rerank 是最大的改進**：hybrid+rerank 的 nDCG@10 為 0.938，比 dense（0.820）與 hybrid（0.737）都顯著較好
   （校正後 p < 0.02）。中文提問的 Recall@1 從 hybrid 的 0.404 提升到 0.865。
2. **rerank 消除了 sparse 對中文題的傷害**：hybrid 在中文題被 sparse 拉低（0.582，中英差距顯著），
   加上 rerank 後中英差距不再顯著（0.902 vs 0.973，p_holm = 1.0）。
3. **dense+rerank 與 hybrid+rerank 差異不顯著**（只有 3 題不同），hybrid 的好處主要在英文題的候選召回。
   問答預設使用 hybrid+rerank。
4. **RRF 常數會影響結果**：程式端 RRF（k = 60）的 hybrid 為 0.737；改寫前使用 Qdrant 內建 RRF 時為 0.797
   （見 [基準報告](retrieval-baseline-2026-12-11.md)）。k 越小越偏重各路的前幾名。k 沒有依這份題庫調整，
   要調需要另建驗證集。rerank 只看前 50 篇候選，所以 hybrid+rerank 不受影響。
5. 仍然失敗：q025-zh（以作者名指定綜述論文，但索引不含作者），所有檢索方式都找不到。

## 成本（RTX 5060 Ti）

- 6 種檢索方式 × 52 題的完整評估約 4 分鐘；reranker 與 bge-m3 合計 GPU 記憶體約 1.6 GB。

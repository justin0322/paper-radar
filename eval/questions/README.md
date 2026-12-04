# 評估題庫

題目由專案作者提供或確認，**不由程式或 LLM 自動產生標準答案**。
題庫檔：`questions.jsonl`（JSON Lines，一行一題）。

```json
{"id": "q001-zh", "pair": "q001", "lang": "zh", "question": "...", "relevant_ids": ["2609.11247"],
 "answerable": true, "key_points": ["..."], "source": "...", "status": "draft", "notes": ""}
```

| 欄位 | 說明 |
|---|---|
| `id` | `<pair>-<lang>`，唯一 |
| `pair` | 同一題的中英版本共用，用於中英提問的成對檢定（Wilcoxon） |
| `lang` | `zh` 或 `en` |
| `relevant_ids` | 相關論文的 arXiv id（不含版本號）。**要列出所有已知相關的論文**，或把題目問得夠具體，否則 Recall／nDCG 會被低估 |
| `answerable` | `false` 表示資料庫內沒有佐證、系統應拒答 |
| `key_points` | 回答應涵蓋的重點，摘自相關論文的摘要；用於檢查引用是否真的支持說法 |
| `status` | `draft`（待作者確認）或 `confirmed`。**評估只使用 `confirmed` 的題目** |

格式由 `tests/test_questions.py` 檢查（不連網路；不檢查論文是否在資料庫）。

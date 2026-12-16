# 評估題庫

題目與標準答案的產生流程：由作者指定主題或論文，LLM 依資料庫內的論文摘要**擬稿**，
作者逐題審核、修改後才標為 `confirmed`。**未經人工審核的草稿不會用於評估**，
`source` 欄位記錄每題的出處與審核狀態。
| 檔案 | 用途 |
|---|---|
| `questions.jsonl` | **測試題**（30 組）：只用來報告最終結果，不拿來調 prompt 或參數 |
| `dev.jsonl` | **驗證題**（13 組）：調 prompt、檢索設定時只看這份。候選論文從資料庫隨機抽樣，並排除測試題用過的論文（`tests/test_questions.py` 檢查不重疊） |

兩份都是 JSON Lines，一行一題，格式相同。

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

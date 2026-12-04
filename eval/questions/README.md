# 評估題庫

題目由專案作者提供或確認，**不由程式或 LLM 自動產生標準答案**。

預計格式（JSON Lines，一行一題，第 2 週定稿）：

```json
{"id": "q001", "lang": "zh", "question": "...", "relevant_ids": ["2xxx.xxxxx"], "answerable": true, "source": "碩論參考文獻", "notes": ""}
```

- `relevant_ids`：相關論文的 arXiv id（不含版本號）。
- `answerable=false`：資料庫內找不到佐證、系統應拒答的題目。
- 同一題的中英版本用相同的 id 前綴（例如 `q001-zh`、`q001-en`），方便做成對檢定。

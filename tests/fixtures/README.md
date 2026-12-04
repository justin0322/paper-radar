# 測試 fixture

- `list_records_page1.xml`、`list_records_page2.xml`：從 arXiv OAI-PMH 實際回應
  （`set=cs:cs:SD`、`from=until=2026-11-02`、`metadataPrefix=arXivRaw`，2026-12-04 抓取）切出的 3 筆紀錄。
  page1 結尾的 resumptionToken 是照實際格式手動加上的，用來測翻頁。
  arXiv metadata 以 CC0 釋出，可放進 repo。
- `deleted_and_edge.xml`：手寫，涵蓋刪除紀錄、舊式 id、作者括號內含逗號、多行標題。
- `error_bad_argument.xml`、`error_no_records.xml`：手寫，依 OAI-PMH 2.0 規格的錯誤回應。

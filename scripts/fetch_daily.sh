#!/usr/bin/env bash
# 每日增量抓取的排程入口：執行 fetch-daily，輸出附加到 data/logs/fetch-daily-YYYY-MM.log
# 由 Windows 工作排程器呼叫（見 deploy/windows/register_daily_task.ps1），也可以手動執行。
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
mkdir -p data/logs
log="data/logs/fetch-daily-$(date +%Y-%m).log"
{
  echo "== start $(date -Is)"
  uv run paper-radar fetch-daily
  rc=$?
  echo "== end $(date -Is) exit=$rc"
} >>"$log" 2>&1
exit "$rc"

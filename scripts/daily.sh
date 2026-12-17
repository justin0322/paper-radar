#!/usr/bin/env bash
# 每日排程入口：增量抓取 → 更新向量索引 → 產生新論文摘要。
# 輸出附加到 data/logs/daily-YYYY-MM.log。由 Windows 工作排程器呼叫
# （見 deploy/windows/register_daily_task.ps1），也可以手動執行。
#
# 索引與摘要需要 Qdrant 與 Ollama：容器沒在跑時會先啟動，做完再停掉（維持原本的狀態）。
# 只想抓取時加 --fetch-only。
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
mkdir -p data/logs
log="data/logs/daily-$(date +%Y-%m).log"

fetch_only=0
[[ "${1:-}" == "--fetch-only" ]] && fetch_only=1

running() {
  local up
  up=$(docker compose ps --status running --services 2>/dev/null)
  grep -qx qdrant <<<"$up" && grep -qx ollama <<<"$up"
}

wait_ready() {
  for _ in $(seq 1 60); do
    if curl -sf http://localhost:6333/readyz >/dev/null &&
      curl -sf http://localhost:11434/api/tags >/dev/null; then
      return 0
    fi
    sleep 2
  done
  return 1
}

step() {
  echo "-- $* ($(date -Is))"
  "$@"
  local s=$?
  [[ $s -ne 0 ]] && rc=$s && echo "-- 失敗 exit=$s"
}

{
  echo "== start $(date -Is)"
  rc=0
  step uv run paper-radar fetch-daily
  if [[ $fetch_only -eq 0 ]]; then
    started=0
    if ! running; then
      echo "-- 啟動 qdrant、ollama"
      docker compose start qdrant ollama && started=1
    fi
    if wait_ready; then
      step uv run --extra embed paper-radar index
      step uv run paper-radar digest
    else
      echo "-- Qdrant 或 Ollama 沒有就緒，略過索引與摘要"
      rc=1
    fi
    if [[ $started -eq 1 ]]; then
      echo "-- 停止 qdrant、ollama（排程啟動的）"
      docker compose stop qdrant ollama
    fi
  fi
  echo "== end $(date -Is) exit=$rc"
} >>"$log" 2>&1
exit "$rc"

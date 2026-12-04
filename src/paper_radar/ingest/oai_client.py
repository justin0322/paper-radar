"""arXiv OAI-PMH client：全域限速（≥3 秒）、503 Retry-After、指數退避、resumptionToken 翻頁。"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from datetime import date

import httpx

from paper_radar.config import ARXIV_MIN_INTERVAL_S, ArxivConfig
from paper_radar.ingest.parser import parse_get_record, parse_list_records
from paper_radar.models import DeletedRecord, OaiPage, Paper

log = logging.getLogger(__name__)

MAX_RETRY_AFTER_S = 600.0
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class HarvestError(RuntimeError):
    pass


class OaiClient:
    def __init__(
        self,
        config: ArxivConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if config.min_request_interval_s < ARXIV_MIN_INTERVAL_S:
            raise ValueError("min_request_interval_s 不可小於 3 秒")
        self._cfg = config
        self._sleep = sleep
        self._clock = clock
        self._last_request_at: float | None = None
        self._http = httpx.Client(
            transport=transport,
            timeout=config.timeout_s,
            headers={"User-Agent": config.user_agent},
            follow_redirects=True,
        )
        self.request_count = 0

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OaiClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---- 限速 ----
    def _wait_for_slot(self) -> None:
        if self._last_request_at is None:
            return
        elapsed = self._clock() - self._last_request_at
        remaining = self._cfg.min_request_interval_s - elapsed
        if remaining > 0:
            self._sleep(remaining)

    def _get(self, params: dict[str, str]) -> bytes:
        attempt = 0
        while True:
            self._wait_for_slot()
            self._last_request_at = self._clock()
            self.request_count += 1
            try:
                resp = self._http.get(self._cfg.oai_base_url, params=params)
            except httpx.TransportError as exc:
                delay = self._backoff(attempt)
                log.warning("連線錯誤 %s，%.0f 秒後重試（第 %d 次）", exc, delay, attempt + 1)
                attempt = self._next_attempt(attempt, exc)
                self._sleep(delay)
                continue

            if resp.status_code == 200:
                return resp.content
            if resp.status_code in RETRYABLE_STATUS:
                delay = self._retry_after(resp) or self._backoff(attempt)
                log.warning(
                    "HTTP %d，%.0f 秒後重試（第 %d 次）", resp.status_code, delay, attempt + 1
                )
                attempt = self._next_attempt(attempt, HarvestError(f"HTTP {resp.status_code}"))
                self._sleep(delay)
                continue
            raise HarvestError(f"HTTP {resp.status_code}: {resp.text[:300]}")

    def _next_attempt(self, attempt: int, exc: Exception) -> int:
        if attempt >= self._cfg.max_retries:
            raise HarvestError(f"重試 {self._cfg.max_retries} 次仍失敗") from exc
        return attempt + 1

    def _backoff(self, attempt: int) -> float:
        return min(self._cfg.min_request_interval_s * (2**attempt), MAX_RETRY_AFTER_S)

    @staticmethod
    def _retry_after(resp: httpx.Response) -> float | None:
        value = resp.headers.get("Retry-After")
        if value is None:
            return None
        try:
            return min(max(float(value), 0.0), MAX_RETRY_AFTER_S)
        except ValueError:
            return None  # HTTP-date 格式就改用退避

    # ---- OAI-PMH ----
    def get_record(self, arxiv_id: str) -> Paper | DeletedRecord:
        """抓單篇論文（arxiv_id 不含版本號）。不存在時拋 OaiError(code=idDoesNotExist)。"""
        return parse_get_record(
            self._get(
                {
                    "verb": "GetRecord",
                    "identifier": f"oai:arXiv.org:{arxiv_id}",
                    "metadataPrefix": "arXivRaw",
                }
            )
        )

    def list_records(self, set_spec: str, from_date: date, until_date: date) -> Iterator[OaiPage]:
        """依 datestamp 區間（含頭尾）逐頁產生 OaiPage。"""
        params: dict[str, str] = {
            "verb": "ListRecords",
            "metadataPrefix": "arXivRaw",
            "set": set_spec,
            "from": from_date.isoformat(),
            "until": until_date.isoformat(),
        }
        while True:
            page = parse_list_records(self._get(params))
            yield page
            if not page.resumption_token:
                return
            params = {"verb": "ListRecords", "resumptionToken": page.resumption_token}

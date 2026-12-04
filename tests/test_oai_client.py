from __future__ import annotations

from datetime import date
from itertools import pairwise

import httpx
import pytest

from paper_radar.config import ArxivConfig
from paper_radar.ingest.oai_client import HarvestError, OaiClient


def _client(cfg, handler, clock):
    return OaiClient(
        cfg, transport=httpx.MockTransport(handler), sleep=clock.sleep, clock=clock.clock
    )


def test_follows_resumption_token_and_sends_params(arxiv_cfg, fake_clock, fixture_bytes):
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen.append(params)
        name = "list_records_page2.xml" if "resumptionToken" in params else "list_records_page1.xml"
        return httpx.Response(200, content=fixture_bytes(name))

    with _client(arxiv_cfg, handler, fake_clock) as client:
        pages = list(client.list_records("cs:cs:SD", date(2026, 11, 2), date(2026, 11, 2)))

    assert [len(p.papers) for p in pages] == [2, 1]
    assert seen[0] == {
        "verb": "ListRecords",
        "metadataPrefix": "arXivRaw",
        "set": "cs:cs:SD",
        "from": "2026-11-02",
        "until": "2026-11-02",
    }
    # 第二頁只帶 verb + resumptionToken（OAI-PMH 規定 token 是 exclusive argument）
    assert set(seen[1]) == {"verb", "resumptionToken"}
    assert seen[1]["resumptionToken"].startswith("verb%3DListRecords")
    assert client.request_count == 2


def test_rate_limit_at_least_3_seconds_between_requests(arxiv_cfg, fake_clock, fixture_bytes):
    request_times: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        request_times.append(fake_clock.now)
        name = (
            "list_records_page2.xml"
            if "resumptionToken" in request.url.params
            else "list_records_page1.xml"
        )
        return httpx.Response(200, content=fixture_bytes(name))

    with _client(arxiv_cfg, handler, fake_clock) as client:
        for _ in range(3):
            list(client.list_records("cs:cs:SD", date(2026, 11, 2), date(2026, 11, 2)))

    gaps = [b - a for a, b in pairwise(request_times)]
    assert len(gaps) == 5
    assert all(g >= 3.0 for g in gaps)


def test_503_retry_after_is_honoured(arxiv_cfg, fake_clock, fixture_bytes):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, headers={"Retry-After": "20"})
        return httpx.Response(200, content=fixture_bytes("list_records_page2.xml"))

    with _client(arxiv_cfg, handler, fake_clock) as client:
        pages = list(client.list_records("cs:cs:SD", date(2026, 11, 2), date(2026, 11, 2)))

    assert len(pages) == 1
    assert 20 in fake_clock.sleeps


def test_gives_up_after_max_retries(arxiv_cfg, fake_clock):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with _client(arxiv_cfg, handler, fake_clock) as client, pytest.raises(HarvestError):
        list(client.list_records("cs:cs:SD", date(2026, 11, 2), date(2026, 11, 2)))
    assert client.request_count == arxiv_cfg.max_retries + 1


def test_transport_error_is_retried(arxiv_cfg, fake_clock, fixture_bytes):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(200, content=fixture_bytes("list_records_page2.xml"))

    with _client(arxiv_cfg, handler, fake_clock) as client:
        pages = list(client.list_records("cs:cs:SD", date(2026, 11, 2), date(2026, 11, 2)))
    assert len(pages) == 1


def test_non_retryable_status_raises_immediately(arxiv_cfg, fake_clock):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad")

    with _client(arxiv_cfg, handler, fake_clock) as client, pytest.raises(HarvestError):
        list(client.list_records("cs:cs:SD", date(2026, 11, 2), date(2026, 11, 2)))
    assert client.request_count == 1


def test_config_rejects_interval_below_arxiv_policy():
    with pytest.raises(ValueError):
        ArxivConfig(min_request_interval_s=1.0)

"""手動加入論文：id 正規化、GetRecord 解析、CLI add、schema 升級。"""

from __future__ import annotations

import re
import sqlite3

import httpx
import pytest
from typer.testing import CliRunner

from paper_radar import cli
from paper_radar.config import ArxivConfig
from paper_radar.ingest.oai_client import OaiClient
from paper_radar.ingest.parser import OaiError, normalize_arxiv_id, parse_get_record
from paper_radar.storage.db import SCHEMA_VERSION, PaperStore


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2306.02050", "2306.02050"),
        ("2306.02050v3", "2306.02050"),
        ("arXiv:2306.02050", "2306.02050"),
        ("https://arxiv.org/abs/2306.02050v2", "2306.02050"),
        ("https://arxiv.org/pdf/2306.02050v2.pdf", "2306.02050"),
        ("cs/0112017", "cs/0112017"),
        ("1906.02530", "1906.02530"),
    ],
)
def test_normalize_arxiv_id(raw, expected):
    assert normalize_arxiv_id(raw) == expected


@pytest.mark.parametrize("raw", ["", "hello", "2306"])
def test_normalize_rejects_garbage(raw):
    with pytest.raises(ValueError):
        normalize_arxiv_id(raw)


def _get_record_xml(fixture_bytes) -> bytes:
    """把 ListRecords fixture 的第一筆包成 GetRecord 回應。"""
    page = fixture_bytes("list_records_page1.xml").decode("utf-8")
    record = re.search(r"<record>.*?</record>", page, flags=re.S).group(0)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">'
        f"<GetRecord>{record}</GetRecord></OAI-PMH>"
    ).encode()


def test_parse_get_record(fixture_bytes):
    paper = parse_get_record(_get_record_xml(fixture_bytes))
    assert paper.arxiv_id == "2408.12633"
    assert paper.latest_version == 6


def test_parse_get_record_not_found(fixture_bytes):
    with pytest.raises(OaiError) as exc:
        parse_get_record(fixture_bytes("get_record_not_found.xml"))
    assert exc.value.code == "idDoesNotExist"


def _mock_client(fixture_bytes, fake_clock, seen):
    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen.append(params)
        if params["identifier"] == "oai:arXiv.org:2408.12633":
            return httpx.Response(200, content=_get_record_xml(fixture_bytes))
        return httpx.Response(200, content=fixture_bytes("get_record_not_found.xml"))

    return OaiClient(
        ArxivConfig(oai_base_url="https://oai.test/oai"),
        transport=httpx.MockTransport(handler),
        sleep=fake_clock.sleep,
        clock=fake_clock.clock,
    )


def test_cli_add_ignores_category_filter_and_reports_failures(
    tmp_path, monkeypatch, fixture_bytes, fake_clock
):
    monkeypatch.chdir(tmp_path)
    # 目標分類刻意不含這篇的分類，add 仍要存進去
    (tmp_path / "config.yaml").write_text(
        "arxiv:\n  categories: [cs.CV]\nkeywords:\n  music: [musical scales]\n", encoding="utf-8"
    )
    db = tmp_path / "t.sqlite"
    monkeypatch.setenv("PAPER_RADAR_DB_PATH", str(db))
    seen: list[dict[str, str]] = []
    monkeypatch.setattr(
        cli, "_make_client", lambda _p: _mock_client(fixture_bytes, fake_clock, seen)
    )

    result = CliRunner().invoke(
        cli.app,
        ["add", "https://arxiv.org/abs/2408.12633v6", "9999.99999", "not-an-id", "--note", "q999"],
    )

    assert result.exit_code == 1  # 有失敗就回 1，但成功的仍會寫入
    assert "[新增] 2408.12633 v6" in result.output
    assert "idDoesNotExist" in result.output
    assert "2 篇失敗" in result.output
    assert seen[0] == {
        "verb": "GetRecord",
        "identifier": "oai:arXiv.org:2408.12633",
        "metadataPrefix": "arXivRaw",
    }
    with PaperStore(db) as store:
        assert store.get_paper_row("2408.12633") is not None
        assert store.manual_ids() == {"2408.12633"}
        assert store.get_tags("2408.12633") == {"music"}


def test_schema_v1_database_is_upgraded(tmp_path):
    path = tmp_path / "old.sqlite"
    PaperStore(path).close()
    conn = sqlite3.connect(path)  # 退回 v1：沒有 manual_papers
    conn.execute("DROP TABLE manual_papers")
    conn.execute("PRAGMA user_version=1")
    conn.commit()
    conn.close()
    with PaperStore(path) as store:
        assert store.conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        store.mark_manual("2306.02050", "x")
        store.mark_manual("2306.02050", "y")
        assert store.manual_ids() == {"2306.02050"}

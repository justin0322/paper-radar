from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pytest

from conftest import make_paper
from paper_radar.digest import (
    DIGEST_PROMPT,
    DigestEntry,
    build_digest,
    clean_author,
    render_digest,
    short_authors,
    summarize_paper,
)
from paper_radar.storage.db import PaperStore


class _FakeLLM:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        return "  第一句。\n第二句  有數字\ufffd 0.17。 "


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('Bj\\"orn Hoffmeister', "Björn Hoffmeister"),
        ("Andr\\'es P\\'erez-L\\'opez", "Andrés Pérez-López"),
        ("Fran\\c{c}ois Germain", "François Germain"),
        ("Pavel Z\\'avi\\v{s}ka", "Pavel Záviška"),
        ("S{\\o}lvi Ystad", "Sølvi Ystad"),
        ("Pawe{\\l} Budzianowski", "Paweł Budzianowski"),
        ("Marius Fai{\\ss}", "Marius Faiß"),
        ('M{\\aa}rten Bj\\"orkman', "Mårten Björkman"),
        ('Asl{\\i} \\"Ozy\\"urek', "Aslı Özyürek"),
        ("Ester Vida\\~na-Vila", "Ester Vidaña-Vila"),
        ("El\\.zbieta Trypka", "Elżbieta Trypka"),
        ("J\\k{e}drzej Kardach", "Jędrzej Kardach"),
        ("Em\\H{o}ke-\\'Agnes Horv\\'at", "Emőke-Ágnes Horvát"),
        ("{\\DJ}ula Na{\\dj}", "Đula Nađ"),
        ("Hung-yi Lee", "Hung-yi Lee"),
    ],
)
def test_clean_author(raw: str, expected: str) -> None:
    assert clean_author(raw) == expected


def test_short_authors() -> None:
    assert short_authors(["A", "B"]) == "A, B"
    assert short_authors(["A", "B", "C", "D"]) == "A, B, C et al."


def test_summarize_paper_normalizes_whitespace() -> None:
    llm = _FakeLLM()
    out = summarize_paper(" Title ", "Abstract.", llm)
    assert out == "第一句。 第二句 有數字 0.17。"
    assert llm.calls[0][0] == {"role": "system", "content": DIGEST_PROMPT}
    assert "標題：Title" in llm.calls[0][1]["content"]


def _entry(pid: str, tags: tuple[str, ...]) -> DigestEntry:
    authors = ("A", "B", "C", "D")
    return DigestEntry(pid, f"Paper {pid}", authors, tags, "cs.CL", "2026-12-16", "重點。")


def test_render_digest_groups_by_first_tag_in_order() -> None:
    entries = [_entry("2612.00002", ("multimodal", "ser")), _entry("2612.00001", ("multimodal",))]
    text = render_digest(date(2026, 12, 17), entries, ["ser", "multimodal"], "qwen3:8b")
    assert text.startswith("# 新論文摘要 2026-12-17")
    assert "共 2 篇" in text and "qwen3:8b" in text
    ser, multimodal = text.index("## ser（1）"), text.index("## multimodal（1）")
    assert ser < multimodal
    assert "[Paper 2612.00002](https://arxiv.org/abs/2612.00002)" in text[ser:multimodal]
    assert "也標記 multimodal" in text
    assert "A, B, C et al." in text


def test_render_empty_digest() -> None:
    assert "沒有符合關鍵字的新論文" in render_digest(date(2026, 12, 13), [], ["ser"], "m")


def test_papers_added_on_and_build_digest(tmp_path) -> None:  # type: ignore[no-untyped-def]
    with PaperStore(tmp_path / "t.sqlite") as store:
        with store.transaction():
            store.upsert_paper(make_paper(arxiv_id="2501.00001"), tags=["ser"])
            store.upsert_paper(make_paper(arxiv_id="2501.00002"), tags=["retrieval"])
            store.upsert_paper(make_paper(arxiv_id="2501.00003"))  # 沒有標記
        today = datetime.now(UTC).date()
        assert [r["arxiv_id"] for r in store.papers_added_on(today)] == [
            "2501.00001",
            "2501.00002",
        ]
        rows = store.papers_added_on(today, ["ser"])
        assert [r["arxiv_id"] for r in rows] == ["2501.00001"]
        assert store.papers_added_on(date(2000, 1, 1)) == []
        entries = build_digest(rows, _FakeLLM())
    assert entries[0].tags == ("ser",)
    assert entries[0].authors == tuple(json.loads('["A. Author", "B. Author"]'))
    assert entries[0].first_submitted == "2025-01-01"

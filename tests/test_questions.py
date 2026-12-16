"""題庫格式檢查（測試題庫與驗證題庫）：欄位齊全、id 唯一、中英成對、arXiv id 格式正確。"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pytest

QDIR = Path(__file__).parent.parent / "eval" / "questions"
FILES = ["questions.jsonl", "dev.jsonl"]
ARXIV_ID = re.compile(r"^(\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Z]{2})?/\d{7})$")
REQUIRED = {"id", "pair", "lang", "question", "relevant_ids", "answerable", "status"}


def _load(name: str) -> list[dict]:
    lines = (QDIR / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@pytest.fixture(scope="module", params=FILES)
def questions(request) -> list[dict]:
    return _load(request.param)


def test_dev_and_test_sets_do_not_overlap():
    """驗證題（調 prompt 用）不可用到測試題的論文，也不可共用題號。"""
    test, dev = _load("questions.jsonl"), _load("dev.jsonl")
    assert not {q["pair"] for q in test} & {q["pair"] for q in dev}
    test_papers = {p for q in test for p in q["relevant_ids"]}
    assert not test_papers & {p for q in dev for p in q["relevant_ids"]}


def test_required_fields_and_values(questions):
    for q in questions:
        assert q.keys() >= REQUIRED, q.get("id")
        assert q["lang"] in {"zh", "en"}
        assert q["status"] in {"draft", "confirmed"}
        assert q["id"] == f"{q['pair']}-{q['lang']}"
        assert q["question"].strip()
        if q["answerable"]:
            assert q["relevant_ids"], f"{q['id']}: 可回答的題目必須有 relevant_ids"


def test_ids_unique(questions):
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids))


def test_arxiv_ids_have_no_version_suffix(questions):
    for q in questions:
        for pid in q["relevant_ids"]:
            assert ARXIV_ID.match(pid), f"{q['id']}: 不合法的 arXiv id {pid!r}（不可含版本號）"


def test_pairs_share_labels(questions):
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        by_pair[q["pair"]].append(q)
    for pair, qs in by_pair.items():
        assert len({q["lang"] for q in qs}) == len(qs), f"{pair}: 同語言重複"
        assert len({tuple(sorted(q["relevant_ids"])) for q in qs}) == 1, f"{pair}: 中英標註不一致"
        assert len({q["answerable"] for q in qs}) == 1, f"{pair}: answerable 不一致"

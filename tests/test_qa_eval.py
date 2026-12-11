from __future__ import annotations

import pytest

from paper_radar.evaluation.metrics import mcnemar_exact
from paper_radar.evaluation.qa_eval import (
    format_qa_report,
    language_match,
    run_qa_eval,
    score_answer,
)
from paper_radar.evaluation.questions import Question
from paper_radar.qa import REFUSAL_MARK, QAResult
from paper_radar.retrieval import SearchResult


def _q(qid: str, lang: str, relevant: tuple[str, ...], answerable: bool = True) -> Question:
    return Question(
        id=f"{qid}-{lang}",
        pair=qid,
        lang=lang,
        question=f"{qid} {lang}",
        relevant_ids=relevant,
        answerable=answerable,
        key_points=(),
        status="confirmed",
    )


def _ctx(*ids: str) -> list[SearchResult]:
    return [SearchResult(i, pid, 1.0, "t", "a", "2026-01-01") for i, pid in enumerate(ids, 1)]


def _r(answer: str, ctx: tuple[str, ...], cites: list[str], refused: bool = False) -> QAResult:
    allowed = set(ctx)
    return QAResult(
        question="",
        answer=answer,
        refused=refused,
        citations=cites,
        invalid_citations=[c for c in cites if c not in allowed],
        contexts=_ctx(*ctx),
    )


def test_score_answerable_grounded() -> None:
    q = _q("q1", "en", ("A", "B"))
    s = score_answer(q, _r("x [arXiv:A] [arXiv:C]", ("A", "B", "C"), ["A", "C"]))
    assert s["refusal_correct"] == 1.0
    assert s["refused_answerable"] == 0.0
    assert s["grounded"] == 1.0
    assert s["citation_precision"] == 0.5
    assert s["citation_recall"] == 0.5
    assert s["invalid_citation"] == 0.0
    assert s["refused_unanswerable"] is None


def test_score_false_refusal_and_invalid() -> None:
    q = _q("q1", "en", ("A",))
    s = score_answer(q, _r(REFUSAL_MARK + "\nno", ("A",), [], refused=True))
    assert s["refusal_correct"] == 0.0
    assert s["grounded"] == 0.0
    assert s["citation_precision"] is None
    assert s["invalid_citation"] is None  # 拒答時不計引用指標

    s = score_answer(q, _r("x [arXiv:Z]", ("A",), ["Z"]))
    assert s["invalid_citation"] == 1.0
    assert s["grounded"] == 0.0
    assert s["citation_recall"] == 0.0


def test_score_unanswerable() -> None:
    q = _q("q9", "zh", (), answerable=False)
    ok = score_answer(q, _r(REFUSAL_MARK + "\n找不到", ("A",), [], refused=True))
    assert ok["refusal_correct"] == 1.0 and ok["refused_unanswerable"] == 1.0
    assert ok["grounded"] is None and ok["refused_answerable"] is None
    bad = score_answer(q, _r("編造的答案", ("A",), []))
    assert bad["refusal_correct"] == 0.0 and bad["uncited"] == 1.0


def test_language_match() -> None:
    assert language_match("zh", "這是回答 [arXiv:1]")
    assert not language_match("zh", "English only")
    assert language_match("en", f"{REFUSAL_MARK}\nNo evidence.")
    assert not language_match("en", f"{REFUSAL_MARK}\n資料不足")


def test_mcnemar_exact() -> None:
    t = mcnemar_exact([True] * 6 + [False], [False] * 6 + [False])
    assert t.n == 6 and t.statistic == 6.0
    assert t.p_value == pytest.approx(2 * 0.5**6)
    assert mcnemar_exact([True, False], [True, False]).p_value is None


def test_run_qa_eval_summary_and_failures() -> None:
    qs = [
        _q("q1", "zh", ("A",)),
        _q("q1", "en", ("A",)),
        _q("q2", "zh", ("B",)),
        _q("q2", "en", ("B",)),
        _q("q3", "zh", (), answerable=False),
        _q("q3", "en", (), answerable=False),
    ]
    replies = {
        "q1 zh": _r("答 [arXiv:A]", ("A",), ["A"]),
        "q1 en": _r("ans [arXiv:A]", ("A",), ["A"]),
        "q2 zh": _r("答 [arXiv:C]", ("C",), ["C"]),  # 檢索沒給相關論文
        "q2 en": _r(REFUSAL_MARK + "\nno", ("B",), [], refused=True),  # 有證據卻拒答
        "q3 zh": _r(REFUSAL_MARK + "\n無", ("A",), [], refused=True),
        "q3 en": _r("made up", ("A",), []),  # 應拒答
    }
    seen: list[str] = []
    res = run_qa_eval(qs, lambda text: replies[text], progress=lambda i, n, r: seen.append(r.qid))
    assert seen == [q.id for q in qs]
    s = res["summary"]["all"]
    assert s["grounded"]["mean"] == pytest.approx(2 / 4)
    assert s["refused_unanswerable"]["mean"] == pytest.approx(1 / 2)
    assert s["refused_answerable"]["n"] == 4
    assert res["failures"] == {
        "retrieval_miss": ["q2-zh"],
        "false_refusal": ["q2-en"],
        "no_refusal": ["q3-en"],
    }
    assert {t["metric"] for t in res["tests"]} == {"refusal_correct", "grounded", "language_match"}
    text = format_qa_report(res)
    assert "grounded" in text and "retrieval_miss" in text

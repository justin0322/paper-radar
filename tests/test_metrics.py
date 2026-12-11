from __future__ import annotations

import math

import pytest

from paper_radar.evaluation.metrics import (
    bootstrap_ci,
    holm_adjust,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    wilcoxon_paired,
)
from paper_radar.evaluation.questions import Question
from paper_radar.evaluation.retrieval_eval import format_report, run_retrieval_eval

RANKED = ["a", "b", "c", "d"]


def test_recall() -> None:
    assert recall_at_k(RANKED, {"b", "x"}, 1) == 0.0
    assert recall_at_k(RANKED, {"b", "x"}, 2) == 0.5
    with pytest.raises(ValueError):
        recall_at_k(RANKED, set(), 1)


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(RANKED, {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"c"}, k=2) == 0.0
    assert reciprocal_rank(RANKED, {"z"}) == 0.0


def test_ndcg() -> None:
    assert ndcg_at_k(RANKED, {"a"}, 10) == 1.0
    assert ndcg_at_k(RANKED, {"b"}, 10) == pytest.approx(1 / math.log2(3))
    # 兩篇相關，排第 1、3：DCG = 1 + 1/log2(4)；IDCG = 1 + 1/log2(3)
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(RANKED, {"a", "c"}, 10) == pytest.approx(expected)
    assert ndcg_at_k(RANKED, {"z"}, 10) == 0.0


def test_bootstrap_is_reproducible() -> None:
    v = [0.0, 1.0, 0.5, 1.0, 0.0, 1.0]
    a, b = bootstrap_ci(v, n_resamples=2000, seed=1), bootstrap_ci(v, n_resamples=2000, seed=1)
    assert a == b
    assert a.low <= a.mean <= a.high
    assert bootstrap_ci([0.7] * 5).low == 0.7


def test_holm_adjust() -> None:
    # 排序後 0.01×3=0.03、0.02×2=0.04、0.04×1=0.04（單調）；None 保留
    assert holm_adjust([0.04, 0.01, None, 0.02]) == pytest.approx([0.04, 0.03, None, 0.04])
    assert holm_adjust([0.9, 0.8]) == [1.0, 1.0]
    assert holm_adjust([]) == []


def test_wilcoxon() -> None:
    assert wilcoxon_paired([1, 1], [1, 1]).p_value is None
    t = wilcoxon_paired([1.0] * 8, [0.0] * 8)
    assert t.n == 8
    assert t.p_value is not None and t.p_value < 0.05


def _q(qid: str, lang: str, rel: tuple[str, ...], answerable: bool = True) -> Question:
    return Question(
        id=f"{qid}-{lang}",
        pair=qid,
        lang=lang,
        question=f"{qid} {lang}",
        relevant_ids=rel,
        answerable=answerable,
        key_points=(),
        status="confirmed",
    )


def test_run_retrieval_eval_skips_unanswerable_and_reports() -> None:
    qs = [
        _q("q1", "zh", ("a",)),
        _q("q1", "en", ("a",)),
        _q("q2", "zh", ("c",)),
        _q("q2", "en", ("c",)),
        _q("q3", "zh", (), answerable=False),
    ]

    def search(query: str, mode: str, k: int) -> list[str]:
        return ["a", "b", "c"] if mode == "good" else ["b", "c", "a"]

    res = run_retrieval_eval(qs, search, ["good", "bad"])
    assert res["n_questions"] == 4
    assert res["n_pairs"] == 2
    assert res["summary"]["good"]["all"]["recall@1"]["mean"] == 0.5
    assert res["summary"]["bad"]["zh"]["recall@1"]["n"] == 2
    assert len(res["per_question"]) == 8
    report = format_report(res)
    assert "| good | all |" in report
    assert "good vs bad" in report

"""問答評估：拒答正確率與引用正確率。

所有指標只用題庫的人工標註（answerable、relevant_ids）自動計算，不用 LLM 當評審。
回答是否涵蓋 key_points 需要人工判讀，不在這裡計分；完整回答存在結果 JSON 供檢查。

定義（每題一筆）：
- refused：回答第一行是拒答標記。
- refusal_correct：可回答題沒有拒答、不可回答題有拒答。
- context_has_relevant：送進 LLM 的參考論文裡至少有一篇標註的相關論文（檢索是否給了證據）。
- grounded：可回答題、沒有拒答，而且至少引用一篇標註的相關論文（端到端的主要指標）。
- citation_precision：引用中屬於相關論文的比例。題庫的相關論文可能沒列全，所以是下界。
- citation_recall：參考論文中的相關論文有多少被引用。
- invalid_citation：引用了參考論文以外的編號（捏造或記錯出處）。
- uncited：沒有拒答，卻一篇都沒引用。
- language_match：中文題的回答含中文；英文題的回答（去掉拒答標記後）不含中文。
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from paper_radar.evaluation.metrics import bootstrap_ci, holm_adjust, mcnemar_exact
from paper_radar.evaluation.questions import Question
from paper_radar.qa import REFUSAL_MARK, QAResult

_CJK = re.compile(r"[一-鿿]")

# 每個指標計算時用的題目範圍
RATES: dict[str, str] = {
    "refusal_correct": "全部題目",
    "refused_unanswerable": "不可回答題",
    "refused_answerable": "可回答題（誤拒率）",
    "context_has_relevant": "可回答題",
    "grounded": "可回答題",
    "citation_precision": "可回答、有回答且有引用",
    "citation_recall": "可回答、有回答、參考論文含相關論文",
    "invalid_citation": "有回答（未拒答）",
    "uncited": "有回答（未拒答）",
    "language_match": "全部題目",
}


@dataclass
class QARecord:
    qid: str
    pair: str
    lang: str
    answerable: bool
    question: str
    answer: str
    refused: bool
    citations: list[str]
    invalid_citations: list[str]
    context_ids: list[str]
    relevant_ids: list[str]
    seconds: float
    retrieval_query: str
    scores: dict[str, float | None]


def language_match(lang: str, answer: str) -> bool:
    text = answer.replace(REFUSAL_MARK, "")
    has_cjk = bool(_CJK.search(text))
    return has_cjk if lang == "zh" else not has_cjk


def score_answer(q: Question, r: QAResult) -> dict[str, float | None]:
    """每題的 0／1 指標；不適用的指標為 None（不計入平均）。"""
    ctx = {c.arxiv_id for c in r.contexts}
    rel = set(q.relevant_ids)
    cited = set(r.citations)
    answered = not r.refused

    def b(x: bool) -> float:
        return 1.0 if x else 0.0

    s: dict[str, float | None] = dict.fromkeys(RATES)
    s["refusal_correct"] = b(r.refused != q.answerable)
    s["language_match"] = b(language_match(q.lang, r.answer))
    if q.answerable:
        s["refused_answerable"] = b(r.refused)
        s["context_has_relevant"] = b(bool(ctx & rel))
        s["grounded"] = b(answered and bool(cited & rel))
        if answered and cited:
            s["citation_precision"] = len(cited & rel) / len(cited)
        if answered and ctx & rel:
            s["citation_recall"] = len(cited & rel & ctx) / len(ctx & rel)
    else:
        s["refused_unanswerable"] = b(r.refused)
    if answered:
        s["invalid_citation"] = b(bool(r.invalid_citations))
        s["uncited"] = b(r.uncited)
    return s


def failure_reason(rec: QARecord) -> str | None:
    """可回答題沒有 grounded 的原因；不可回答題沒拒答則為 'no_refusal'。"""
    if not rec.answerable:
        return None if rec.refused else "no_refusal"
    if rec.scores["grounded"]:
        return None
    if not rec.scores["context_has_relevant"]:
        return "retrieval_miss"  # 參考論文裡沒有相關論文
    if rec.refused:
        return "false_refusal"  # 有證據卻拒答
    return "cited_other"  # 有回答，但沒有引用相關論文


def run_qa_eval(
    questions: Sequence[Question],
    answer: Callable[[str], QAResult],
    seed: int = 42,
    progress: Callable[[int, int, QARecord], None] | None = None,
) -> dict[str, Any]:
    records: list[QARecord] = []
    for i, q in enumerate(questions, start=1):
        r = answer(q.question)
        rec = QARecord(
            qid=q.id,
            pair=q.pair,
            lang=q.lang,
            answerable=q.answerable,
            question=q.question,
            answer=r.answer,
            refused=r.refused,
            citations=r.citations,
            invalid_citations=r.invalid_citations,
            context_ids=[c.arxiv_id for c in r.contexts],
            relevant_ids=list(q.relevant_ids),
            seconds=round(r.seconds, 2),
            retrieval_query=r.retrieval_query or q.question,
            scores=score_answer(q, r),
        )
        records.append(rec)
        if progress:
            progress(i, len(questions), rec)

    summary: dict[str, Any] = {}
    for lang in ("all", "zh", "en"):
        rows = [r for r in records if lang == "all" or r.lang == lang]
        summary[lang] = {}
        for metric in RATES:
            v = [x for r in rows if (x := r.scores[metric]) is not None]
            if not v:
                summary[lang][metric] = {"mean": None, "ci95": None, "n": 0}
                continue
            ci = bootstrap_ci(v, seed=seed)
            summary[lang][metric] = {"mean": ci.mean, "ci95": [ci.low, ci.high], "n": len(v)}

    # 中英提問比較：同一組題目的二元結果，exact McNemar
    tests: list[dict[str, Any]] = []
    for metric in ("refusal_correct", "grounded", "language_match"):
        by = {(r.pair, r.lang): r.scores[metric] for r in records}
        pairs = sorted(
            p
            for p in {r.pair for r in records}
            if by.get((p, "zh")) is not None and by.get((p, "en")) is not None
        )
        t = mcnemar_exact([by[(p, "zh")] == 1 for p in pairs], [by[(p, "en")] == 1 for p in pairs])
        tests.append(
            {
                "compare": "zh vs en",
                "metric": metric,
                "n_pairs": len(pairs),
                "n_discordant": t.n,
                "zh_only": None if t.statistic is None else int(t.statistic),
                "p": t.p_value,
            }
        )
    for t, p_holm in zip(tests, holm_adjust([t["p"] for t in tests]), strict=True):
        t["p_holm"] = p_holm

    failures: dict[str, list[str]] = {}
    for rec in records:
        if reason := failure_reason(rec):
            failures.setdefault(reason, []).append(rec.qid)

    secs = [r.seconds for r in records]
    return {
        "n_questions": len(records),
        "n_answerable": sum(r.answerable for r in records),
        "n_unanswerable": sum(not r.answerable for r in records),
        "summary": summary,
        "tests": tests,
        "failures": failures,
        "latency_s": {
            "mean": statistics.fmean(secs) if secs else None,
            "median": statistics.median(secs) if secs else None,
            "max": max(secs) if secs else None,
        },
        "per_question": [asdict(r) for r in records],
    }


def _fmt(m: dict[str, Any]) -> str:
    if m["mean"] is None:
        return "—"
    return f"{m['mean']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]（n={m['n']}）"


def format_qa_report(result: dict[str, Any]) -> str:
    s = result["summary"]
    lines = [
        f"題數：{result['n_questions']}（可回答 {result['n_answerable']}、"
        f"不可回答 {result['n_unanswerable']}）",
        "",
        "| 指標 | 範圍 | 全部 | 中文 | 英文 |",
        "|---|---|---|---|---|",
    ]
    for metric, scope in RATES.items():
        cells = [_fmt(s[lang][metric]) for lang in ("all", "zh", "en")]
        lines.append(f"| {metric} | {scope} | " + " | ".join(cells) + " |")
    lines += ["", "中英提問比較（exact McNemar，雙尾；p_holm 為 Holm 校正後）：", ""]
    for t in result["tests"]:
        p = "—（沒有不一致的配對）" if t["p"] is None else f"{t['p']:.4f}，p_holm={t['p_holm']:.4f}"
        lines.append(
            f"- {t['metric']}：{t['n_pairs']} 組，不一致 {t['n_discordant']} 組"
            f"（只有中文成立 {t['zh_only'] if t['zh_only'] is not None else 0}），p={p}"
        )
    lines += ["", "失敗分類："]
    if not result["failures"]:
        lines.append("- 無")
    for reason, ids in result["failures"].items():
        lines.append(f"- {reason}（{len(ids)}）：{', '.join(ids)}")
    lat = result["latency_s"]
    if lat["mean"] is not None:
        lines += [
            "",
            f"每題耗時：平均 {lat['mean']:.1f} 秒、中位數 {lat['median']:.1f} 秒、"
            f"最長 {lat['max']:.1f} 秒",
        ]
    return "\n".join(lines)

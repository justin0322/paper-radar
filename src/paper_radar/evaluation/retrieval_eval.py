"""檢索評估：對 confirmed 且可回答的題目，比較 dense / sparse / hybrid，並比較中英提問。

拒答題（answerable=false）沒有相關論文，不計入檢索指標；它們在問答評估中測拒答正確率。
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from paper_radar.evaluation.metrics import (
    bootstrap_ci,
    holm_adjust,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    wilcoxon_paired,
)
from paper_radar.evaluation.questions import Question

KS = (1, 5, 10, 20)
PRIMARY = "ndcg@10"


@dataclass
class QuestionResult:
    qid: str
    pair: str
    lang: str
    mode: str
    ranked: list[str]
    first_relevant_rank: int | None
    metrics: dict[str, float] = field(default_factory=dict)


def score_ranking(ranked: Sequence[str], relevant: Sequence[str]) -> dict[str, float]:
    m = {f"recall@{k}": recall_at_k(ranked, relevant, k) for k in KS}
    m["mrr@20"] = reciprocal_rank(ranked, relevant, 20)
    m["ndcg@10"] = ndcg_at_k(ranked, relevant, 10)
    return m


def run_retrieval_eval(
    questions: Sequence[Question],
    search: Callable[[str, str, int], list[str]],
    modes: Sequence[str],
    seed: int = 42,
) -> dict[str, Any]:
    """search(query, mode, k) → 排序後的 arXiv id。回傳可直接存成 JSON 的結果。"""
    qs = [q for q in questions if q.answerable]
    depth = max(KS)
    per_q: list[QuestionResult] = []
    for mode in modes:
        for q in qs:
            ranked = search(q.question, mode, depth)
            first = next((i for i, p in enumerate(ranked, 1) if p in q.relevant_ids), None)
            per_q.append(
                QuestionResult(
                    qid=q.id,
                    pair=q.pair,
                    lang=q.lang,
                    mode=mode,
                    ranked=ranked,
                    first_relevant_rank=first,
                    metrics=score_ranking(ranked, q.relevant_ids),
                )
            )

    metric_names = list(per_q[0].metrics) if per_q else []

    def values(mode: str, metric: str, lang: str | None = None) -> list[float]:
        rows = [r for r in per_q if r.mode == mode and (lang is None or r.lang == lang)]
        rows.sort(key=lambda r: (r.pair, r.lang))
        return [r.metrics[metric] for r in rows]

    summary: dict[str, Any] = {}
    for mode in modes:
        summary[mode] = {}
        for lang in (None, "zh", "en"):
            key = lang or "all"
            summary[mode][key] = {}
            for metric in metric_names:
                v = values(mode, metric, lang)
                ci = bootstrap_ci(v, seed=seed)
                summary[mode][key][metric] = {
                    "mean": ci.mean,
                    "ci95": [ci.low, ci.high],
                    "n": len(v),
                }

    tests: list[dict[str, Any]] = []
    for a, b in itertools.combinations(modes, 2):
        for metric in (PRIMARY, "recall@10"):
            t = wilcoxon_paired(values(a, metric), values(b, metric))
            tests.append(
                {"compare": f"{a} vs {b}", "metric": metric, "n_nonzero": t.n, "p": t.p_value}
            )
    for mode in modes:
        t = wilcoxon_paired(values(mode, PRIMARY, "zh"), values(mode, PRIMARY, "en"))
        tests.append(
            {"compare": f"{mode}: zh vs en", "metric": PRIMARY, "n_nonzero": t.n, "p": t.p_value}
        )
    # 多重比較：所有檢定視為同一族，用 Holm-Bonferroni 校正
    adjusted = holm_adjust([t["p"] for t in tests])
    for t, p_holm in zip(tests, adjusted, strict=True):
        t["p_holm"] = p_holm

    return {
        "n_questions": len(qs),
        "n_pairs": len({q.pair for q in qs}),
        "modes": list(modes),
        "summary": summary,
        "tests": tests,
        "per_question": [r.__dict__ for r in per_q],
    }


def format_report(result: dict[str, Any]) -> str:
    lines = [
        f"題數：{result['n_questions']}（{result['n_pairs']} 組中英對照，只含可回答題）",
        "",
        "| mode | lang | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR@20 | nDCG@10 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode, by_lang in result["summary"].items():
        for lang, m in by_lang.items():
            cells = [
                f"{m[k]['mean']:.3f}"
                for k in ("recall@1", "recall@5", "recall@10", "recall@20", "mrr@20")
            ]
            nd = m["ndcg@10"]
            cells.append(f"{nd['mean']:.3f} [{nd['ci95'][0]:.3f}, {nd['ci95'][1]:.3f}]")
            lines.append(f"| {mode} | {lang} | " + " | ".join(cells) + " |")
    lines += ["", "Wilcoxon signed-rank（雙尾，成對；p_holm 為 Holm-Bonferroni 校正後）：", ""]
    for t in result["tests"]:
        p = "—（差值全為 0）" if t["p"] is None else f"{t['p']:.4f}，p_holm={t['p_holm']:.4f}"
        lines.append(f"- {t['compare']}（{t['metric']}）：n={t['n_nonzero']}，p={p}")
    return "\n".join(lines)

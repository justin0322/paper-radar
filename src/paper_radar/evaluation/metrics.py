"""檢索指標（二元相關）與統計：bootstrap 信賴區間、Wilcoxon signed-rank 與 McNemar 成對檢定。"""

from __future__ import annotations

import math
import random
from collections.abc import Collection, Sequence
from dataclasses import dataclass


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    if not relevant:
        raise ValueError("relevant 不可為空")
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(
    ranked: Sequence[str], relevant: Collection[str], k: int | None = None
) -> float:
    for i, pid in enumerate(ranked[:k] if k else ranked, start=1):
        if pid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(i + 1) for i, pid in enumerate(ranked[:k], start=1) if pid in relevant
    )
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


@dataclass(frozen=True)
class CI:
    mean: float
    low: float
    high: float


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 42
) -> CI:
    """平均值的 percentile bootstrap 信賴區間（固定 seed，可重現）。"""
    if not values:
        raise ValueError("values 不可為空")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    lo = means[int((alpha / 2) * n_resamples)]
    hi = means[min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))]
    return CI(mean=sum(values) / n, low=lo, high=hi)


@dataclass(frozen=True)
class PairedTest:
    n: int  # 差值非 0 的題數
    statistic: float | None
    p_value: float | None  # 差值全為 0 時無法檢定


def holm_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni 校正（step-down），None（無法檢定）不計入、原樣保留。"""
    idx = sorted((i for i, p in enumerate(p_values) if p is not None), key=lambda i: p_values[i])
    m = len(idx)
    out: list[float | None] = list(p_values)
    running = 0.0
    for rank, i in enumerate(idx):
        adj = min(1.0, (m - rank) * p_values[i])  # type: ignore[operator]
        running = max(running, adj)  # 保持單調
        out[i] = running
    return out


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> PairedTest:
    """成對二元結果的 exact McNemar 檢定（雙尾）：只看不一致的配對，以 binomial(n, 0.5) 檢定。

    statistic 為「a 成立、b 不成立」的配對數。
    """
    from scipy.stats import binomtest

    if len(a) != len(b):
        raise ValueError("a、b 長度不同")
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = only_a + only_b
    if n == 0:
        return PairedTest(n=0, statistic=None, p_value=None)
    return PairedTest(n=n, statistic=float(only_a), p_value=float(binomtest(only_a, n).pvalue))


def wilcoxon_paired(a: Sequence[float], b: Sequence[float]) -> PairedTest:
    """雙尾 Wilcoxon signed-rank（去除 0 差值）。題數少時 p 值僅供參考。"""
    from scipy.stats import wilcoxon

    if len(a) != len(b):
        raise ValueError("a、b 長度不同")
    diffs = [x - y for x, y in zip(a, b, strict=True) if x != y]
    if not diffs:
        return PairedTest(n=0, statistic=None, p_value=None)
    res = wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
    return PairedTest(n=len(diffs), statistic=float(res.statistic), p_value=float(res.pvalue))

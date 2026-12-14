"""Exact / closed-form statistics for paired comparisons of model configs (plan §9d Layer B).

No random sampling: Wilson intervals, exact binomial / McNemar / sign / Wilcoxon tests, Holm correction,
Pareto front. Drafted by the local Qwen3.5-35B via ask_local; reviewed and tested against hand values by Claude.
"""
from __future__ import annotations

import math


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Calculate Wilson score interval for binomial proportion."""
    if n < 0 or successes < 0 or successes > n:
        raise ValueError("Invalid inputs: n must be >= 0, 0 <= successes <= n")
    if n == 0:
        return (0.0, 1.0)
    p_hat = successes / n
    denom = 1 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    half_width = (z / denom) * math.sqrt((p_hat * (1 - p_hat) / n) + (z * z / (4 * n * n)))
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    return (lower, upper)

def binom_cdf(k: int, n: int, p: float = 0.5) -> float:
    """Calculate cumulative distribution function P(X <= k) for Binomial(n, p)."""
    if n < 0 or p < 0.0 or p > 1.0:
        raise ValueError("Invalid inputs: n must be >= 0, 0 <= p <= 1")
    if k < 0:
        return 0.0
    if n == 0:
        return 1.0 if k >= 0 else 0.0
    total = 0.0
    for i in range(k + 1):
        total += math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
    return total

def mcnemar_exact(b: int, c: int) -> float:
    """Calculate two-sided exact McNemar p-value for paired pass/fail data."""
    if b < 0 or c < 0:
        raise ValueError("Invalid inputs: b and c must be >= 0")
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf(min(b, c), n, 0.5))

def holm(pvalues: list[float]) -> list[float]:
    """Apply Holm-Bonferroni correction to a list of p-values."""
    if not pvalues:
        return []
    for p in pvalues:
        if p < 0.0 or p > 1.0:
            raise ValueError("Invalid input: p-values must be in [0, 1]")
    m = len(pvalues)
    indexed = sorted(enumerate(pvalues), key=lambda x: x[1])
    adjusted = [1.0] * m
    current_max = 0.0
    for j, (orig_idx, p) in enumerate(indexed):
        adj = (m - j) * p
        current_max = max(current_max, adj)
        adjusted[orig_idx] = min(1.0, current_max)
    return adjusted

def sign_test(diffs: list[float]) -> float:
    """Calculate two-sided exact sign test p-value for paired differences."""
    non_zero = [d for d in diffs if d != 0.0]
    n = len(non_zero)
    if n == 0:
        return 1.0
    k = sum(1 for d in non_zero if d > 0)
    return min(1.0, 2 * binom_cdf(min(k, n - k), n, 0.5))

def wilcoxon_signed_rank_exact(diffs: list[float]) -> float:
    """Calculate two-sided exact Wilcoxon signed-rank p-value using DP."""
    non_zero = [d for d in diffs if d != 0.0]
    n = len(non_zero)
    if n == 0:
        return 1.0
    # average ranks of |d| (ties share the mean rank), kept in the ORIGINAL order of the diffs
    order = sorted(range(n), key=lambda k: abs(non_zero[k]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and abs(non_zero[order[j]]) == abs(non_zero[order[i]]):
            j += 1
        for k in order[i:j]:
            ranks[k] = (i + 1 + j) / 2.0
        i = j
    scaled_ranks = [round(r * 2) for r in ranks]  # exact integers
    total_sum = sum(scaled_ranks)
    counts = [0] * (total_sum + 1)
    counts[0] = 1
    for r in scaled_ranks:
        for s in range(total_sum, r - 1, -1):
            counts[s] += counts[s - r]
    w_plus = sum(r for r, d in zip(scaled_ranks, non_zero) if d > 0)
    total_subsets = 2 ** n
    p_le = sum(counts[:w_plus + 1]) / total_subsets
    p_ge = sum(counts[w_plus:]) / total_subsets
    return min(1.0, 2 * min(p_le, p_ge))

def pareto_front(points: dict[str, tuple[float, ...]]) -> list[str]:
    """Return names of points not dominated by any other point (higher is better)."""
    if not points:
        return []
    names = list(points.keys())
    front = []
    for i, name_i in enumerate(names):
        dominated = False
        for j, name_j in enumerate(names):
            if i == j:
                continue
            vec_i = points[name_i]
            vec_j = points[name_j]
            if len(vec_i) != len(vec_j):
                raise ValueError("All points must have same dimensionality")
            # j dominates i: j >= i everywhere and > somewhere
            ge_all = all(vj >= vi for vi, vj in zip(vec_i, vec_j))
            gt_one = any(vj > vi for vi, vj in zip(vec_i, vec_j))
            if ge_all and gt_one:
                dominated = True
                break
        if not dominated:
            front.append(name_i)
    return front

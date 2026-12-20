"""The statistical decision rules: 95% t intervals, Welch differences, paired differences, verdicts."""
from __future__ import annotations

import math
import statistics

_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
         10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 20: 2.086, 30: 2.042}


def t975(df: int) -> float:
    """Two-sided 95% Student t quantile. Between table entries it uses the next smaller df, whose
    quantile is larger, so intervals are slightly too wide rather than too narrow."""
    return _T975[max(k for k in _T975 if k <= max(1, df))]


def ci(xs: list[float]) -> tuple[float, float, float] | None:
    """(mean, low, high): a 95% t interval for the mean. None and non-finite values are dropped."""
    xs = [x for x in xs if x is not None and math.isfinite(x)]
    if len(xs) < 2:
        return None
    m, se = statistics.fmean(xs), statistics.stdev(xs) / math.sqrt(len(xs))
    return m, m - t975(len(xs) - 1) * se, m + t975(len(xs) - 1) * se


def welch(a: list[float], b: list[float]) -> tuple[float, float, float] | None:
    """mean(a) - mean(b) with a Welch 95% interval."""
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else len(a) + len(b) - 2
    m = statistics.fmean(a) - statistics.fmean(b)
    t = t975(max(1, int(df)))
    return m, m - t * se, m + t * se


def paired(a: list[float], b: list[float]) -> tuple[float, float]:
    """Mean of a - b, pair by pair, and its standard error."""
    d = [x - y for x, y in zip(a, b)]
    return statistics.fmean(d), statistics.stdev(d) / math.sqrt(len(d))


def verdict(interval, sesoi: float) -> str:
    """Classify a (mean, low, high) interval against the smallest effect size of interest (SESOI).

    Checked in this order, so the categories never overlap:
      no meaningful effect      the whole interval lies inside (-SESOI, +SESOI), whether or not it
                                excludes 0: any effect is too small to matter
      supported                 the interval lies above 0 ("(above SESOI)": also above +SESOI)
      opposite direction        the interval lies below 0
      inconclusive: add seeds   the interval contains 0 and reaches beyond +-SESOI
    """
    if interval is None:
        return "not enough seeds"
    _, lo, hi = interval
    if -sesoi < lo and hi < sesoi:
        return "no meaningful effect"
    if lo > 0:
        return "supported" + (" (above SESOI)" if lo > sesoi else "")
    if hi < 0:
        return "opposite direction"
    return "inconclusive: add seeds"


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation (ties get average ranks)."""
    rx, ry = _ranks(x), _ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return num / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def spearman_permutation_p(x: list[float], y: list[float], n: int = 20000, seed: int = 0) -> float:
    """Two-sided permutation p-value of the Spearman correlation (y shuffled, seeded)."""
    import random
    rng, rho, hits = random.Random(seed), abs(spearman(x, y)), 0
    ys = list(y)
    for _ in range(n):
        rng.shuffle(ys)
        hits += abs(spearman(x, ys)) >= rho - 1e-12
    return (hits + 1) / (n + 1)

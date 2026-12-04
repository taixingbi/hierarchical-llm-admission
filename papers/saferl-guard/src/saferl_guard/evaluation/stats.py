"""Paired statistics over matched seeds (docs/EXPERIMENT_DESIGN.md §Statistics).

numpy only: bootstrap CI of the mean paired difference, exact Wilcoxon signed-rank
(two-sided, zeros dropped, average ranks for ties, exact null by enumeration of
sign patterns over the observed ranks), Holm step-down correction.
"""

from __future__ import annotations

import itertools

import numpy as np


def bootstrap_ci(diffs: list[float], n_resamples: int = 10_000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_resamples, d.size))].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def _ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size)
    sorted_a = a[order]
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def wilcoxon_exact(diffs: list[float], tol: float = 1e-12) -> float:
    """Two-sided exact p-value of the Wilcoxon signed-rank test. 1.0 if all diffs are 0."""
    d = np.asarray([x for x in diffs if abs(x) > tol], dtype=float)
    n = d.size
    if n == 0:
        return 1.0
    if n > 20:
        raise ValueError("exact enumeration limited to n <= 20")
    r = _ranks(np.abs(d))
    w_plus = float(r[d > 0].sum())
    total = float(r.sum())
    stat = min(w_plus, total - w_plus)
    count = 0
    for signs in itertools.product((0, 1), repeat=n):
        wp = float(np.dot(signs, r))
        if min(wp, total - wp) <= stat + 1e-9:
            count += 1
    return min(1.0, count / 2**n)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def paired(policy_vals: list[float], ref_vals: list[float], seed: int = 0) -> dict:
    diffs = [a - b for a, b in zip(policy_vals, ref_vals) if a is not None and b is not None]
    lo, hi = bootstrap_ci(diffs, seed=seed)
    return {
        "n": len(diffs),
        "mean_diff": float(np.mean(diffs)) if diffs else None,
        "median_diff": float(np.median(diffs)) if diffs else None,
        "ci95": [lo, hi],
        "wilcoxon_p": wilcoxon_exact(diffs),
    }

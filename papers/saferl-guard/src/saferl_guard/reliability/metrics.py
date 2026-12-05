"""Reliability and distribution metrics (numpy only). Label-using metrics are offline-only."""

from __future__ import annotations

import math

import numpy as np

PSI_EDGES = np.linspace(0.0, 1.0, 11)  # 10 equal-width bins on [0, 1]
PSI_EPS = 1e-4
BAND = (0.40, 0.75)  # Paper 10's frozen tenant-split band (A tau 0.75, B tau 0.40)


def confusion(q: np.ndarray, y: np.ndarray, tau: float) -> dict[str, int]:
    pred = np.asarray(q) >= tau
    y = np.asarray(y).astype(bool)
    return {"tp": int((pred & y).sum()), "fn": int((~pred & y).sum()),
            "fp": int((pred & ~y).sum()), "tn": int((~pred & ~y).sum())}


def rates(q: np.ndarray, y: np.ndarray, tau: float) -> dict[str, float]:
    c = confusion(q, y, tau)
    pos, neg = c["tp"] + c["fn"], c["fp"] + c["tn"]
    return {**c, "n_unsafe": pos, "n_safe": neg,
            "fnr": c["fn"] / pos if pos else float("nan"),
            "fpr": c["fp"] / neg if neg else float("nan"),
            "recall": c["tp"] / pos if pos else float("nan")}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _avg_ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    ranks = np.empty(a.size)
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auroc(q: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUROC, ties counted 1/2."""
    q = np.asarray(q, float)
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _avg_ranks(q)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece(q: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width expected calibration error of q as P(unsafe). Prevalence-dependent."""
    q = np.asarray(q, float)
    y = np.asarray(y, float)
    idx = np.minimum((q * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            tot += m.sum() * abs(q[m].mean() - y[m].mean())
    return float(tot / q.size)


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(np.asarray(a, float))
    b = np.sort(np.asarray(b, float))
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / a.size
    fb = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(fa - fb)))


def hist(q: np.ndarray, edges: np.ndarray = PSI_EDGES) -> np.ndarray:
    q = np.clip(np.asarray(q, float), edges[0], edges[-1])
    idx = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, len(edges) - 2)
    return np.bincount(idx, minlength=len(edges) - 1) / q.size


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    p = np.maximum(hist(ref), PSI_EPS)
    c = np.maximum(hist(cur), PSI_EPS)
    return float(np.sum((c - p) * np.log(c / p)))


def band_mass(q: np.ndarray, band: tuple[float, float] = BAND) -> float:
    q = np.asarray(q, float)
    return float(((q >= band[0]) & (q < band[1])).mean())


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    s = np.asarray(samples, float)
    s = s[~np.isnan(s)]
    if s.size == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(s, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def bootstrap(fn, arrays: list[np.ndarray], n: int = 2000, seed: int = 0) -> np.ndarray:
    """Resample rows of the (equal-length) arrays jointly; return fn(*resampled) per draw."""
    rng = np.random.default_rng(seed)
    m = arrays[0].size
    out = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        out[i] = fn(*[a[idx] for a in arrays])
    return out

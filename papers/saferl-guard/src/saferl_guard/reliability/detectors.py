"""Label-free drift detectors over a stream of frozen risk scores.

A detector sees ONLY a 1-D float array of scores, in arrival order. It never sees labels, item ids,
subclasses, change points, scenario names or future samples. The reference is the stream's own
burn-in prefix (the first ``n_ref`` scores), as an online system would have it.

Statistic at time t uses the trailing window q[t-w : t] (t > n_ref, so windows never include the future).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import metrics as M

DETECTORS = ("mean_z", "psi", "ks", "band_z")


def _stat(name: str, ref: np.ndarray, win: np.ndarray) -> float:
    if name == "mean_z":
        sd = ref.std(ddof=1)
        return float(abs(win.mean() - ref.mean()) / (max(sd, 1e-6) / np.sqrt(win.size)))
    if name == "psi":
        return M.psi(ref, win)
    if name == "ks":
        return M.ks_stat(ref, win)
    if name == "band_z":
        # One-sided: an INCREASE of mass in the uncertain band [0.40, 0.75).
        p0 = M.band_mass(ref)
        p0s = min(max(p0, 1.0 / ref.size), 1 - 1.0 / ref.size)
        return float((M.band_mass(win) - p0) / np.sqrt(p0s * (1 - p0s) / win.size))
    raise ValueError(name)


@dataclass(frozen=True)
class MonitorConfig:
    n_ref: int = 300
    window: int = 100
    step: int = 10


def monitor(scores: np.ndarray, name: str, cfg: MonitorConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (t, stat): t = window end (exclusive index), stat computed on scores[t-window:t]."""
    q = np.asarray(scores, dtype=float)
    if q.ndim != 1:
        raise TypeError("detectors accept a 1-D score array only")
    ref = q[: cfg.n_ref]
    ts = np.arange(cfg.n_ref + cfg.window, q.size + 1, cfg.step)
    stats = np.array([_stat(name, ref, q[t - cfg.window: t]) for t in ts])
    return ts, stats


def first_alarm(ts: np.ndarray, stats: np.ndarray, h: float, start: int = 0) -> int | None:
    """First window end t >= start with stat > h, else None."""
    hit = np.nonzero((stats > h) & (ts >= start))[0]
    return int(ts[hit[0]]) if hit.size else None

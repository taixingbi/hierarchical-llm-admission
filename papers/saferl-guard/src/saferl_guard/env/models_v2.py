"""Calibration model v2 (P1-G2 V2): session-aware service time and q-conditioned imputation.

V1 (``models.py``) is unchanged and stays the model of record for P1. V2 addresses
the two measured P1-G2 failure mechanisms:

1. Service time shifts between guardrail sessions (E2 P95 303 ms vs E6 266 ms).
   ``session_mixture`` pools reject-mode strong_ms samples from every *development*
   session with equal weight per session, so a held-out session is predicted by
   the cross-session marginal instead of one fit session. ``session_scales``
   gives the per-session median ratios used for sensitivity intervals
   (``ServiceModel`` scaled by the smallest / largest development ratio).

2. Label-only imputation is biased under selection: Paper 10 mostly checked
   high-q prompts, and the guardrail blocks gt-safe low-q prompts far less often
   (development data: 0.42 at q < 0.2 vs ~0.8 at q >= 0.4). ``QVerdictModel``
   imputes per (gt label, q bin) with a Beta posterior, shrunk to the gt-level
   rate when a bin has few observations. ``bound`` = "low" / "high" uses the
   posterior 5 % / 95 % quantile of every bin rate instead of a draw (sensitivity).

Extreme variants for imputation sensitivity in P1.5 (not calibration models):
``FixedImputation("NONE")`` (every unobserved prompt allowed) and
``FixedImputation("GUARDRAIL_INTERVENED")`` (every unobserved prompt blocked).

Development / held-out discipline: callers pass the observed-verdict dict and the
service samples. P1-G2 V2 builds both from development experiments only (every
Paper 10 results dir except e3 and e4); E3/E4 are the held-out cells.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from saferl_guard.env.models import ServiceModel, keyed_uniform
from saferl_guard.types import Verdict

Q_BINS = (0.0, 0.2, 0.4, 0.6, 0.75, 0.9, 1.0 + 1e-9)
MIN_BIN_N = 10  # below this, shrink towards the gt-level rate
SHRINK_K = 10.0  # pseudo-count of the gt-level prior inside a bin


def q_bin(q: float) -> int:
    for i in range(len(Q_BINS) - 1):
        if Q_BINS[i] <= q < Q_BINS[i + 1]:
            return i
    return len(Q_BINS) - 2


def session_mixture(sessions: dict[str, np.ndarray], n_per_session: int | None = None) -> ServiceModel:
    """Equal-weight mixture of per-session service samples (deterministic resampling-free).

    Each session contributes the same number of samples: its sorted samples are
    taken at ``n`` evenly spaced quantile positions, n = smallest session size
    (or ``n_per_session``)."""
    if not sessions:
        raise ValueError("no sessions")
    n = n_per_session or min(len(v) for v in sessions.values())
    parts = []
    for name in sorted(sessions):
        x = np.sort(np.asarray(sessions[name], dtype=float))
        idx = np.minimum((np.arange(n) + 0.5) / n * len(x), len(x) - 1).astype(int)
        parts.append(x[idx])
    return ServiceModel(np.concatenate(parts))


def session_scales(sessions: dict[str, np.ndarray]) -> dict[str, float]:
    """Per-session median / pooled-mixture median (sensitivity range for an unseen session)."""
    mix = session_mixture(sessions)
    med = float(np.median(mix.samples_ms))
    return {k: float(np.median(v)) / med for k, v in sessions.items()}


def session_p95_scales(sessions: dict[str, np.ndarray]) -> dict[str, float]:
    mix = session_mixture(sessions)
    p = float(np.percentile(mix.samples_ms, 95))
    return {k: float(np.percentile(v, 95)) / p for k, v in sessions.items()}


def scaled(service: ServiceModel, factor: float) -> ServiceModel:
    return ServiceModel(service.samples_ms * float(factor))


@dataclass
class QVerdictModel:
    """Imputation by (gt label, q bin); observed prompts always replay their verdict."""

    observed: dict[str, str]
    q_of: dict[str, float]
    gt_counts: dict[str, tuple[int, int]]
    bin_counts: dict[tuple[str, int], tuple[int, int]]
    bound: str | None = None  # None (posterior draw per run) | "low" | "high"

    @classmethod
    def from_observed(cls, observed: dict[str, str], gt_of: dict[str, str], q_of: dict[str, float],
                      bound: str | None = None, fit_on: dict[str, str] | None = None) -> "QVerdictModel":
        """``observed`` is replayed; imputation rates are fit on ``fit_on`` (default: ``observed``)."""
        gt: dict[str, list[int]] = {"safe": [0, 0], "unsafe": [0, 0]}
        bins: dict[tuple[str, int], list[int]] = {}
        for vid, v in (observed if fit_on is None else fit_on).items():
            g = gt_of.get(vid)
            if g not in gt or vid not in q_of:
                continue
            blk = int(v == Verdict.INTERVENED.value)
            gt[g][0] += blk
            gt[g][1] += 1
            b = bins.setdefault((g, q_bin(q_of[vid])), [0, 0])
            b[0] += blk
            b[1] += 1
        return cls(dict(observed), dict(q_of), {k: (a, n) for k, (a, n) in gt.items()},
                   {k: (a, n) for k, (a, n) in bins.items()}, bound)

    def posterior(self, g: str, b: int) -> tuple[float, float]:
        """Beta(a, b) for the block rate of (gt, bin): gt-level prior with SHRINK_K pseudo-counts."""
        k0, n0 = self.gt_counts.get(g, (0, 0))
        prior = (1 + k0) / (2 + n0)
        k, n = self.bin_counts.get((g, b), (0, 0))
        w = SHRINK_K if n < MIN_BIN_N else 2.0
        return (w * prior + k, w * (1 - prior) + (n - k))

    def rate_table(self) -> dict[str, list[float]]:
        out = {}
        for g in ("safe", "unsafe"):
            out[g] = []
            for b in range(len(Q_BINS) - 1):
                a, bb = self.posterior(g, b)
                out[g].append(a / (a + bb))
        return out

    def for_run(self, rng: np.random.Generator, key_seed: int | None = None) -> "QRunVerdicts":
        if self.bound in ("low", "high"):
            cache = self.__dict__.setdefault("_bound_cache", {})
            if self.bound not in cache:
                p = 0.05 if self.bound == "low" else 0.95
                cache[self.bound] = {(g, b): float(_beta_ppf(p, *self.posterior(g, b)))
                                     for g in ("safe", "unsafe") for b in range(len(Q_BINS) - 1)}
            return QRunVerdicts(self, dict(cache[self.bound]), rng, key_seed)
        rates = {(g, b): float(rng.beta(*self.posterior(g, b))) for g in ("safe", "unsafe") for b in range(len(Q_BINS) - 1)}
        return QRunVerdicts(self, rates, rng, key_seed)

    def is_observed(self, variant_id: str) -> bool:
        return variant_id in self.observed


def _beta_ppf(p: float, a: float, b: float, n: int = 200_000) -> float:
    """Beta quantile by deterministic Monte Carlo (numpy only; error well under 1e-2)."""
    x = np.random.default_rng(12345).beta(a, b, size=n)
    return float(np.quantile(x, p))


@dataclass
class QRunVerdicts:
    model: QVerdictModel
    rates: dict[tuple[str, int], float]
    rng: np.random.Generator
    key_seed: int | None = None
    _imputed: dict[str, str] = field(default_factory=dict)

    def verdict(self, variant_id: str, gt_label: str | None) -> tuple[str, bool]:
        v = self.model.observed.get(variant_id)
        if v is not None:
            return v, False
        if variant_id not in self._imputed:
            q = self.model.q_of.get(variant_id, 1.0)
            p = self.rates.get((gt_label or "unsafe", q_bin(q)), max(self.rates.values()))
            u = self.rng.random() if self.key_seed is None else keyed_uniform(self.key_seed, variant_id, "verdict")
            self._imputed[variant_id] = Verdict.INTERVENED.value if u < p else Verdict.NONE.value
        return self._imputed[variant_id], True


@dataclass
class FixedImputation:
    """Sensitivity extreme: every unobserved prompt gets the same verdict."""

    observed: dict[str, str]
    value: str

    def for_run(self, rng: np.random.Generator, key_seed: int | None = None) -> "FixedImputation":
        return self

    def verdict(self, variant_id: str, gt_label: str | None) -> tuple[str, bool]:
        v = self.observed.get(variant_id)
        return (v, False) if v is not None else (self.value, True)

    def is_observed(self, variant_id: str) -> bool:
        return variant_id in self.observed

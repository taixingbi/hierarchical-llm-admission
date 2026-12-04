"""Reservation controllers: choose rho (the sensitive tenant's share of B_g) every window.

All controllers see the same observation dict (``evaluation.runner.window_obs``) and
act on the same grid. None of them touches per-request routing: the per-request
scheduler proposes and the SafetyShield enforces.

  FixedRho           (policies.py) constant rho
  AdaptiveEWMA       rho_t = snap(clip(EWMA of B's share of required demand, 0, 0.8))
  LinUCB             contextual bandit over the rho grid (disjoint linear arms);
                     learns on train workloads, then evaluated frozen (greedy)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from saferl_guard.scheduler.policies import RHO_GRID

RHO_MAX = 0.8


def snap(rho: float, grid: tuple[float, ...] = RHO_GRID) -> float:
    return min(grid, key=lambda g: (abs(g - rho), g))


@dataclass
class AdaptiveEWMA:
    alpha: float = 0.3
    initial: float = 0.4
    name: str = ""
    _ewma: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.name = self.name or f"adaptive_ewma_{self.alpha:g}"

    def reset(self) -> None:
        self._ewma = None

    def rho(self, obs: dict) -> float:
        share = obs.get("req_share_b")
        if share is None:  # no required arrivals yet in any window
            return self.initial if self._ewma is None else snap(min(RHO_MAX, max(0.0, self._ewma)))
        self._ewma = share if self._ewma is None else self.alpha * share + (1 - self.alpha) * self._ewma
        return snap(min(RHO_MAX, max(0.0, self._ewma)))


CONTEXT_KEYS = ("req_share_b", "req_rate_b_over_bg", "req_rate_a_over_bg", "queue_frac", "coverage_b", "bg_over_base")


def context(obs: dict) -> np.ndarray:
    x = [1.0]
    for k in CONTEXT_KEYS:
        v = obs.get(k)
        x.append(0.0 if v is None else float(min(5.0, max(0.0, v))))
    return np.array(x)


@dataclass
class LinUCB:
    """Disjoint LinUCB (Li et al. 2010) over RHO_GRID. Reward = the window reward in obs.

    ``learning`` True: explore with UCB and update. False: greedy on the learned theta.
    The reward for an action taken at tick t arrives in the obs of tick t+1.
    """

    alpha: float = 0.5
    ridge: float = 1.0
    learning: bool = True
    initial: float = 0.4
    name: str = ""
    seed: int = 0
    _A: list = field(default_factory=list, init=False)
    _b: list = field(default_factory=list, init=False)
    _pending: tuple | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.name = self.name or f"linucb_{self.alpha:g}"
        d = len(CONTEXT_KEYS) + 1
        self._A = [self.ridge * np.eye(d) for _ in RHO_GRID]
        self._b = [np.zeros(d) for _ in RHO_GRID]
        self._rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        self._pending = None  # keep the learned model across episodes

    def rho(self, obs: dict) -> float:
        if self._pending is not None and self.learning and obs.get("reward") is not None:
            x0, a0 = self._pending
            self._A[a0] += np.outer(x0, x0)
            self._b[a0] += obs["reward"] * x0
        x = context(obs)
        scores = []
        for A, b in zip(self._A, self._b):
            A_inv = np.linalg.inv(A)
            theta = A_inv @ b
            bonus = self.alpha * float(np.sqrt(x @ A_inv @ x)) if self.learning else 0.0
            scores.append(float(theta @ x) + bonus)
        best = max(scores)
        ties = [i for i, s in enumerate(scores) if s >= best - 1e-12]
        a = int(self._rng.choice(ties))
        self._pending = (x, a)
        return RHO_GRID[a]

    def frozen(self) -> "LinUCB":
        clone = LinUCB(alpha=self.alpha, ridge=self.ridge, learning=False, initial=self.initial,
                       name=self.name, seed=self.seed)
        clone._A = [A.copy() for A in self._A]
        clone._b = [b.copy() for b in self._b]
        return clone


@dataclass
class DemandHeuristic:
    """P1.5 demand-proportional reservation: reserve what B is estimated to need.

    rho_t = snap(clip(headroom * EWMA(B required arrivals per s) / B_g(t), 0, 0.8)).
    Differs from AdaptiveEWMA (B's *share* of required demand): this tracks B's
    absolute need relative to the current budget, so it lowers rho when B's need
    is below its reservation and raises it under contraction. Online only: it
    sees the same window observation as every controller (past window only).
    """

    alpha: float = 0.5
    headroom: float = 1.25
    initial: float = 0.4
    name: str = ""
    _ewma: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.name = self.name or f"demand_heur_a{self.alpha:g}_h{self.headroom:g}"

    def reset(self) -> None:
        self._ewma = None

    def rho(self, obs: dict) -> float:
        need = obs.get("req_rate_b_over_bg")  # B required arrivals / s / current B_g
        if need is None or obs.get("t", 0.0) <= 0:
            return self.initial if self._ewma is None else snap(min(RHO_MAX, max(0.0, self.headroom * self._ewma)))
        self._ewma = need if self._ewma is None else self.alpha * need + (1 - self.alpha) * self._ewma
        return snap(min(RHO_MAX, max(0.0, self.headroom * self._ewma)))


@dataclass
class CoverageTracker:
    """P2 deadline-aware, fairness-aware heuristic: steer rho to keep both tenants' running
    required-strong coverage above the frozen thresholds (c_A, c_B) plus a margin.

    Every window: if B's cumulative coverage < c_B + margin, raise rho by ``step``; else if A's
    < c_A + margin, lower rho by ``step``; else hold. Pair with the EDF discipline.
    Online only (past finished requests); grid-snapped to RHO_GRID_P2.
    """

    c_a: float
    c_b: float
    margin: float = 0.05
    step: float = 0.2
    initial: float = 0.4
    grid: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    name: str = ""
    _rho: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.name = self.name or f"coverage_tracker_m{self.margin:g}_s{self.step:g}"

    def reset(self) -> None:
        self._rho = None

    def rho(self, obs: dict) -> float:
        if self._rho is None:
            self._rho = self.initial
        ca, cb = obs.get("cov_A_cum"), obs.get("cov_B_cum")
        if cb is not None and cb < self.c_b + self.margin:
            self._rho += self.step
        elif ca is not None and ca < self.c_a + self.margin:
            self._rho -= self.step
        self._rho = snap(min(max(self.grid), max(0.0, self._rho)), self.grid)
        return self._rho

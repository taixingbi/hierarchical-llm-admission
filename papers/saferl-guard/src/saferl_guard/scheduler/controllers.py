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

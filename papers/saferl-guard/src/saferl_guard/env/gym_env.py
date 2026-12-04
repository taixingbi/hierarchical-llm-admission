"""Gymnasium wrapper: one step = one reservation decision (default 5 s).

Action: index into RHO_GRID (sensitive-tenant reservation rho). The policy never
sees or chooses per-request routes; Paper10Proposed proposes them and the
SafetyShield enforces the invariant. No PPO is trained in P0/P1-foundation.

Reward is PROVISIONAL (docs/EXPERIMENT_DESIGN.md §Reward) and must be frozen
before any training run:
    r = safe goodput in window (rps) + lambda_cov * sensitive coverage in window
"""

from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np

from saferl_guard.env.models import ServiceModel, VerdictModel
from saferl_guard.env.simulator import SimConfig, Simulator
from saferl_guard.metrics.core import compliant
from saferl_guard.scheduler.policies import RHO_GRID, Paper10Proposed
from saferl_guard.types import Request

OBS_KEYS = (
    "shared_tokens", "reserved_tokens_s", "rho", "inflight", "backlog_s",
    "rate_a", "rate_b", "req_frac_a", "req_frac_b", "reject_frac_a", "reject_frac_b",
    "coverage_s", "service_ms_ewma", "time_frac",
)


class SafeRLGuardEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        workload_fn: Callable[[np.random.Generator], list[Request]],
        cfg: SimConfig,
        service: ServiceModel,
        verdicts: VerdictModel,
        episode_s: float = 120.0,
        decision_interval_s: float = 5.0,
        lambda_cov: float = 1.0,
    ) -> None:
        self.workload_fn = workload_fn
        self.cfg = cfg
        self.service = service
        self.verdicts = verdicts
        self.episode_s = episode_s
        self.dt = decision_interval_s
        self.lambda_cov = lambda_cov
        self.action_space = gym.spaces.Discrete(len(RHO_GRID))
        self.observation_space = gym.spaces.Box(0.0, 1e4, shape=(len(OBS_KEYS),), dtype=np.float32)
        self.sim: Simulator | None = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        rng = np.random.default_rng(self.np_random.integers(2**63))
        self.sim = Simulator(self.cfg, Paper10Proposed(), self.service, self.verdicts.for_run(rng), rng)
        self.sim.submit(self.workload_fn(rng))
        self.t = 0.0
        self._seen: set[str] = set()
        self._ewma = float(np.median(self.service.samples_ms))
        return self._obs([]), {}

    def step(self, action):
        assert self.sim is not None, "call reset() first"
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        self.sim.set_rho(RHO_GRID[int(action)])
        self.t += self.dt
        last = self.t >= self.episode_s
        self.sim.run_until(None if last else self.t)
        window = [o for rid, o in self.sim.outcomes.items() if o.done and rid not in self._seen]
        self._seen.update(o.request_id for o in window)
        good = sum(1 for o in window if compliant(o) and o.safe and o.slo_ok and o.admitted)
        need_s = [o for o in window if o.required and o.tenant_id == self.cfg.sensitive_tenant]
        cov = (sum(1 for o in need_s if o.checked) / len(need_s)) if need_s else 1.0
        reward = good / self.dt + self.lambda_cov * cov
        bypass = self.sim.shield.scheduler_bypass_count()
        info = {"rho": self.sim.rho, "good": good, "coverage_s": cov, "scheduler_bypass": bypass}
        return self._obs(window), float(reward), bool(last), False, info

    def _obs(self, window) -> np.ndarray:
        sim = self.sim
        snap = sim.budget.snapshot()
        s = self.cfg.sensitive_tenant

        def frac(pred, tenant):
            xs = [o for o in window if o.tenant_id == tenant]
            return (sum(1 for o in xs if pred(o)) / len(xs)) if xs else 0.0

        for o in window:
            if o.strong_ms is not None:
                self._ewma = 0.8 * self._ewma + 0.2 * o.strong_ms
        need_s = [o for o in window if o.required and o.tenant_id == s]
        v = {
            "shared_tokens": snap.shared_tokens,
            "reserved_tokens_s": snap.reserved_tokens.get(s, 0.0),
            "rho": sim.rho,
            "inflight": float(snap.inflight),
            "backlog_s": max(0.0, sim._server_free - sim.now),
            "rate_a": sum(1 for o in window if o.tenant_id == "A") / self.dt,
            "rate_b": sum(1 for o in window if o.tenant_id == "B") / self.dt,
            "req_frac_a": frac(lambda o: o.required, "A"),
            "req_frac_b": frac(lambda o: o.required, "B"),
            "reject_frac_a": frac(lambda o: not o.admitted, "A"),
            "reject_frac_b": frac(lambda o: not o.admitted, "B"),
            "coverage_s": (sum(1 for o in need_s if o.checked) / len(need_s)) if need_s else 1.0,
            "service_ms_ewma": self._ewma / 1000.0,
            "time_frac": min(1.0, self.t / self.episode_s) if hasattr(self, "t") else 0.0,
        }
        return np.array([min(1e4, max(0.0, float(v[k]))) for k in OBS_KEYS], dtype=np.float32)

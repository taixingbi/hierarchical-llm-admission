"""P1 baseline runner: workload suite, matched traces, policy specs, episode metrics.

Matched traces: for a (workload, split, seed) the request list, the per-run verdict
rates, every imputed verdict, and every guardrail service draw are fixed by the
seed (common random numbers), so policies differ only by their decisions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np

from saferl_guard.env.models import ServiceModel, VerdictModel
from saferl_guard.env.simulator import SimConfig, Simulator
from saferl_guard.metrics.core import compliant, summarize
from saferl_guard.scheduler.controllers import AdaptiveEWMA, LinUCB
from saferl_guard.scheduler.policies import FixedRho, Paper10Proposed
from saferl_guard.scheduler.queueing import DeadlineQueueScheduler
from saferl_guard.types import Request, TenantPolicy
from saferl_guard.workloads.generator import MixPhase, WorkloadSpec, generate
from saferl_guard.workloads.paper10 import PromptInfo

DECISION_S = 5.0
LAMBDA_COV = 1.0  # frozen: docs/PROTOCOL.md §Reward (P1-G4)
BASE_BG = 0.4


# ------------------------------------------------------------------ workloads
@dataclass(frozen=True)
class Workload:
    name: str
    spec: WorkloadSpec
    bg_rps: float = BASE_BG
    rate_schedule: tuple[tuple[float, float], ...] = ()
    slo_ms: tuple[float, float] = (600.0, 800.0)  # (A, B)
    regime: str = ""

    def tenants(self) -> dict[str, TenantPolicy]:
        return {
            "A": TenantPolicy("A", 0.75, self.slo_ms[0]),
            "B": TenantPolicy("B", 0.40, self.slo_ms[1], sensitive=True),
        }


def workload_suite() -> list[Workload]:
    """configs/experiments.yaml#p1_baselines_v1. Immutable once cited."""
    poisson = dict(arrival="poisson", rate_rps=3.01, duration_s=120.0)
    burst = dict(arrival="burst", rate_rps=3.01, duration_s=120.0, burst_factor=3.0, burst_on_s=10.0, burst_period_s=40.0)
    return [
        Workload("paper10_slots", WorkloadSpec(arrival="slots", rate_rps=3.01, duration_s=120.0, phases=(MixPhase(0, 0.7),)),
                 regime="token-bound, Paper 10 schedule"),
        Workload("bursty", WorkloadSpec(**burst, phases=(MixPhase(0, 0.7),)), regime="bursts x3, 10 s every 40 s"),
        Workload("mix_shift", WorkloadSpec(**poisson, phases=(MixPhase(0, 0.9), MixPhase(40, 0.3), MixPhase(80, 0.7))),
                 regime="tenant mix steps 90->30->70 % A"),
        Workload("contraction", WorkloadSpec(**burst, phases=(MixPhase(0, 0.7),)), rate_schedule=((60.0, 0.2),),
                 regime="bursts + B_g 0.4 -> 0.2 at 60 s"),
        Workload("tight_deadline", WorkloadSpec(**burst, phases=(MixPhase(0, 0.5),)), slo_ms=(400.0, 600.0),
                 regime="bursts, 50 % A, deadlines 400/600 ms"),
    ]


def make_requests(w: Workload, pool: list[PromptInfo], seed: int, split: str) -> list[Request]:
    return generate(pool, w.spec, np.random.default_rng(seed), prefix=f"{w.name}/{split}/s{seed}/")


# ------------------------------------------------------------------ policies
@dataclass
class PolicySpec:
    name: str
    family: str  # baseline number / label in the report
    make_scheduler: Callable[[], Any]
    make_controller: Callable[[], Any]
    queue: bool = True
    discipline: str = "fifo_wc"
    wf_weights: dict[str, float] = field(default_factory=lambda: {"A": 1.0, "B": 1.0})
    priority_order: tuple[str, ...] = ("B", "A")
    initial_rho: float = 0.0


class TimedScheduler:
    """Wraps a per-request scheduler to measure decision overhead."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = getattr(inner, "name", type(inner).__name__)
        self.ns = 0
        self.calls = 0
        import inspect

        self._wants_queue = "queue" in inspect.signature(inner.propose).parameters

    def propose(self, req, tenant, budget, t, queue=None):
        t0 = time.perf_counter_ns()
        out = self.inner.propose(req, tenant, budget, t, queue=queue) if self._wants_queue else self.inner.propose(req, tenant, budget, t)
        self.ns += time.perf_counter_ns() - t0
        self.calls += 1
        return out


def paper10_reference() -> PolicySpec:
    """Baseline 1: Paper 10 Proposed, reject overflow, binary estimator, rho = 0.4."""
    return PolicySpec("paper10_rho0.4", "1 Paper 10 fixed ρ=0.4 (reject mode)", Paper10Proposed,
                      lambda: FixedRho(0.4), queue=False, discipline="paper10_poll", initial_rho=0.4)


def queue_baselines(*, wf_share_b: float, best_rho: float, ewma_alpha: float, linucb: LinUCB | None) -> list[PolicySpec]:
    sched = lambda: DeadlineQueueScheduler(estimator="refill")  # noqa: E731
    w_b = min(0.95, max(0.05, wf_share_b))
    out = [
        PolicySpec("fifo", "2 FIFO (ρ=0)", sched, lambda: FixedRho(0.0), discipline="fifo", initial_rho=0.0),
        PolicySpec("strict_priority", "3 strict priority B (ρ=0.8)", sched, lambda: FixedRho(0.8),
                   discipline="priority", initial_rho=0.8),
        PolicySpec("weighted_fair", f"4 weighted fair (w_B=ρ={w_b:.2f})", sched, lambda: FixedRho(round(min(0.8, w_b), 4)),
                   discipline="weighted_fair", wf_weights={"A": 1.0 - w_b, "B": w_b}, initial_rho=round(min(0.8, w_b), 4)),
        PolicySpec("best_fixed_rho", f"5 best fixed ρ={best_rho:.1f} (val)", sched, lambda: FixedRho(best_rho),
                   initial_rho=best_rho),
        PolicySpec("adaptive_ewma", f"6 adaptive EWMA α={ewma_alpha:g}", sched, lambda: AdaptiveEWMA(ewma_alpha),
                   initial_rho=0.4),
    ]
    if linucb is not None:
        frozen = linucb.frozen()
        out.append(PolicySpec("linucb", f"7 LinUCB α={linucb.alpha:g} (frozen)", sched, lambda: frozen.frozen(),
                              initial_rho=0.4))
    return out


def fixed_rho_spec(rho: float) -> PolicySpec:
    return PolicySpec(f"fixed_rho_{rho:.1f}", f"fixed ρ={rho:.1f}", lambda: DeadlineQueueScheduler(estimator="refill"),
                      lambda: FixedRho(rho), initial_rho=rho)


# ------------------------------------------------------------------ episodes
def window_obs(sim: Simulator, t: float, dt: float, seen: set[str], bg_base: float = BASE_BG) -> dict:
    """Observation for controllers at tick t: the window (t-dt, t]. Same keys for every controller."""
    arrived = [o for o in sim.outcomes.values() if t - dt < o.arrival_s <= t]
    done = [o for rid, o in sim.outcomes.items() if o.done and rid not in seen]
    seen.update(o.request_id for o in done)
    req_a = sum(1 for o in arrived if o.required and o.tenant_id == "A")
    req_b = sum(1 for o in arrived if o.required and o.tenant_id == "B")
    need_b = [o for o in done if o.required and o.tenant_id == "B"]
    cov_b = (sum(1 for o in need_b if o.checked) / len(need_b)) if need_b else 1.0
    good = sum(1 for o in done if compliant(o) and o.safe and o.slo_ok and o.admitted)
    bg = sim.budget.bg_rps
    return {
        "t": t,
        "req_share_b": (req_b / (req_a + req_b)) if (req_a + req_b) else None,
        "req_rate_b_over_bg": req_b / dt / bg,
        "req_rate_a_over_bg": req_a / dt / bg,
        "queue_frac": len(sim.queue) / max(1, sim.cfg.queue_max),
        "coverage_b": cov_b,
        "bg_over_base": bg / bg_base,
        "rho": sim.rho,
        "reward": (good / dt + LAMBDA_COV * cov_b) if t > 0 else None,
    }


def jain(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    if not xs or sum(x * x for x in xs) == 0:
        return None
    return (sum(xs) ** 2) / (len(xs) * sum(x * x for x in xs))


def run_episode(policy: PolicySpec, w: Workload, reqs: list[Request], service: ServiceModel, vm: VerdictModel,
                seed: int, controller: Any | None = None) -> dict:
    rng = np.random.default_rng(seed)
    cfg = SimConfig(
        tenants=w.tenants(), bg_rps=w.bg_rps, initial_rho=policy.initial_rho, queue=policy.queue,
        queue_discipline=policy.discipline, queue_deadline="slo", queue_timeout_s=2.0,
        priority_order=policy.priority_order, wf_weights=dict(policy.wf_weights),
        rate_schedule=w.rate_schedule, crn_seed=seed,
    )
    sched = TimedScheduler(policy.make_scheduler())
    sim = Simulator(cfg, sched, service, vm.for_run(np.random.default_rng(seed), key_seed=seed), rng)
    sim.submit(reqs)
    ctrl = controller if controller is not None else policy.make_controller()
    if hasattr(ctrl, "reset"):
        ctrl.reset()
    seen: set[str] = set()
    t, ctrl_ns, ticks, rhos = 0.0, 0, 0, []
    while sim.pending_events():
        obs = window_obs(sim, t, DECISION_S, seen, BASE_BG)
        t0 = time.perf_counter_ns()
        rho = ctrl.rho(obs)
        ctrl_ns += time.perf_counter_ns() - t0
        ticks += 1
        rhos.append(rho)
        if rho != sim.rho:
            sim.set_rho(rho)
        t += DECISION_S
        sim.run_until(t)
    if hasattr(ctrl, "rho") and isinstance(ctrl, LinUCB) and ctrl.learning:
        ctrl.rho(window_obs(sim, t, DECISION_S, seen, BASE_BG))  # credit the final window
    outs = list(sim.outcomes.values())
    duration = w.spec.duration_s
    s = summarize(outs, duration)
    good_by = {tn: s["by_tenant"].get(tn, {}).get("safe_slo_goodput", 0.0) for tn in ("A", "B")}
    n_by = {tn: s["by_tenant"].get(tn, {}).get("n", 0) for tn in ("A", "B")}
    norm = [good_by[tn] * duration / n_by[tn] if n_by[tn] else None for tn in ("A", "B")]
    req = [o for o in outs if o.required]
    s.update({
        "objective": s["safe_slo_goodput"] + LAMBDA_COV * (s["sensitive_coverage"] if s["sensitive_coverage"] is not None else 1.0),
        "deadline_misses": sum(1 for o in req if not (o.checked and o.slo_ok)),
        "queue_timeouts": sum(1 for o in outs if o.reason == "queue_timeout"),
        "fair_jain": jain(norm),
        "fair_ratio_b_over_a": (norm[1] / norm[0]) if (norm[0] and norm[1] is not None) else None,
        "shield_bypass": sim.shield.scheduler_bypass_count(),
        "budget_ok": sim.budget.granted <= sim.budget.initial_allowance + sim.budget.capacity_accrued + 1e-9,
        "overhead_ctrl_us": ctrl_ns / max(1, ticks) / 1e3,
        "overhead_sched_us": sched.ns / max(1, sched.calls) / 1e3,
        "rho_mean": float(np.mean(rhos)) if rhos else None,
        "max_queue_len": sim.max_queue_len,
    })
    s.pop("by_tenant", None)
    return s


def required_share_b(w: Workload, pool: list[PromptInfo], seeds: list[int], split: str) -> float:
    """B's share of required demand on the given traces (used to fix weighted-fair weights on val)."""
    tens = w.tenants()
    a = b = 0
    for sd in seeds:
        for r in make_requests(w, pool, sd, split):
            if tens[r.tenant_id].requires_strong(r.q):
                a += r.tenant_id == "A"
                b += r.tenant_id == "B"
    return b / (a + b) if (a + b) else 0.5


def with_initial(policy: PolicySpec, rho: float) -> PolicySpec:
    return replace(policy, initial_rho=rho)

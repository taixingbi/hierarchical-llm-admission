"""P1.5 episode runner, schedule controller and approximate hindsight oracle.

Episode semantics are those of P1 (``evaluation.runner.run_episode``): queue mode,
DeadlineQueueScheduler(refill), SLO-based queue deadline, 2 s queue timeout,
common random numbers keyed by the seed, controller called every 5 s on the
past window only. P1.5 adds scenario-driven configs (time-varying B_g,
provider latency and faults, per-scenario deadlines), per-phase metrics,
timelines (rho, queue depth at 1 s), adaptation lag, switching counts, recovery
time, and the time-varying budget invariant.

Oracle semantics (offline upper-bound analysis, never a deployable policy)
  * Action: rho in RHO_GRID, piecewise constant over fixed epochs of
    ``epoch_s`` (default 20 s, i.e. every 4th controller tick). The first
    epoch's rho is the initial rho.
  * Transitions use the deployable semantics exactly: ``GuardrailBudget.set_shares``
    at the epoch boundary (refill at old rates up to now, B's reserved bucket
    keeps min(burst, tokens) if rho stays > 0, is dropped if rho -> 0, starts
    empty if rho 0 -> >0; shared bucket clipped to burst). Queue, inflight
    checks and every bucket carry over; nothing is reset at a boundary.
  * Every candidate schedule is scored end to end on the full episode (one
    continuous simulation), on the same matched trace, with the frozen J.
  * Search: start from the best constant rho for this trace (hindsight static),
    then coordinate ascent over epochs (try every rho per epoch, keep strict
    improvements) until a full pass makes no improvement or ``max_passes``.
    This is a local search, so the result is a *bounded / approximate hindsight
    oracle*: a lower bound on the true hindsight optimum over this schedule
    class, not a proven global upper bound.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from saferl_guard.env.simulator import Outcome, SimConfig, Simulator
from saferl_guard.evaluation.runner import (
    BASE_BG,
    DECISION_S,
    LAMBDA_COV,
    PolicySpec,
    TimedScheduler,
    jain,
    window_obs,
)
from saferl_guard.metrics.core import compliant, summarize
from saferl_guard.scheduler.controllers import LinUCB
from saferl_guard.scheduler.policies import RHO_GRID, FixedRho
from saferl_guard.scheduler.queueing import DeadlineQueueScheduler
from saferl_guard.types import Request
from saferl_guard.workloads.scenarios import Scenario

SAMPLE_S = 1.0  # queue-depth timeline resolution


# ------------------------------------------------------------------ controllers
@dataclass
class ScheduleController:
    """Open-loop rho schedule by epoch (oracle / clairvoyant schedules only)."""

    schedule: tuple[float, ...]
    epoch_s: float = 20.0
    name: str = "schedule"

    def rho(self, obs: dict) -> float:
        k = int(obs.get("t", 0.0) // self.epoch_s + 1e-9)
        return self.schedule[min(k, len(self.schedule) - 1)]


def fixed_spec(rho: float, discipline: str = "fifo_wc") -> PolicySpec:
    return PolicySpec(f"fixed_rho_{rho:.1f}" + ("" if discipline == "fifo_wc" else f"_{discipline}"),
                      f"fixed ρ={rho:.1f} ({discipline})", lambda: DeadlineQueueScheduler(estimator="refill"),
                      lambda: FixedRho(rho), discipline=discipline, initial_rho=rho)


def schedule_spec(schedule: tuple[float, ...], epoch_s: float, name: str = "oracle") -> PolicySpec:
    return PolicySpec(name, name, lambda: DeadlineQueueScheduler(estimator="refill"),
                      lambda: ScheduleController(tuple(schedule), epoch_s), initial_rho=schedule[0])


# ------------------------------------------------------------------ episode
def _disruption_ends(sc: Scenario) -> list[float]:
    ends = [b for _, b, _ in sc.burst_a] + [b for _, b, _ in sc.burst_b]
    prev = sc.bg_rps
    for t, bg in sc.bg_schedule:
        if bg > prev:
            ends.append(t)
        prev = bg
    prev_s = 1.0
    for t, s in sc.service_scale:
        if s < prev_s:
            ends.append(t)
        prev_s = s
    return sorted(e for e in set(ends) if e < sc.duration_s)


def _phase_metrics(sc: Scenario, outs: list[Outcome]) -> dict:
    res = {}
    for name, a, b in sc.phase_bounds():
        dur = max(b - a, 1e-9)
        ph = [o for o in outs if a <= o.arrival_s < b]
        good = [o for o in ph if compliant(o) and o.safe and o.slo_ok and o.admitted]
        row: dict[str, Any] = {"t0": a, "t1": b, "n": len(ph), "safe_slo_goodput": len(good) / dur}
        for k in ("A", "B"):
            need = [o for o in ph if o.tenant_id == k and o.required]
            row[f"n_req_{k}"] = len(need)
            row[f"coverage_{k}"] = (sum(1 for o in need if o.checked) / len(need)) if need else None
        row["deadline_misses"] = sum(1 for o in ph if o.required and not (o.checked and o.slo_ok))
        row["queue_timeouts"] = sum(1 for o in ph if o.reason == "queue_timeout")
        cb = row["coverage_B"]
        row["objective"] = row["safe_slo_goodput"] + LAMBDA_COV * (cb if cb is not None else 1.0)
        res[name] = row
    return res


def cumulative_obs(sim: Simulator) -> dict:
    """Past-only cumulative per-tenant coverage of finished required requests, and queue depth."""
    out = {}
    for k in ("A", "B"):
        need = [o for o in sim.outcomes.values() if o.done and o.required and o.tenant_id == k]
        out[f"cov_{k}_cum"] = (sum(1 for o in need if o.checked) / len(need)) if need else None
        out[f"n_req_{k}_cum"] = len(need)
        out[f"queue_{k}"] = sum(1 for r in sim.queue.waiting.values() if r.tenant_id == k)
    return out


def make_sim_config(policy: PolicySpec, sc: Scenario, seed: int, overrides: dict | None = None) -> SimConfig:
    cfg = SimConfig(
        tenants=sc.tenants(), bg_rps=sc.bg_rps, initial_rho=policy.initial_rho, queue=policy.queue,
        queue_discipline=policy.discipline, queue_deadline="slo", queue_timeout_s=2.0,
        priority_order=policy.priority_order, wf_weights=dict(policy.wf_weights),
        rate_schedule=tuple(sc.bg_schedule), crn_seed=seed,
        service_scale_schedule=tuple(sc.service_scale), fault_schedule=tuple(sc.fault_schedule),
        guardrail_timeout_s=sc.guardrail_timeout_s,
    )
    for k, v in (overrides or {}).items():  # P2: resource model, concurrency, borrow rule, lock
        if not hasattr(cfg, k):
            raise ValueError(f"unknown SimConfig field {k}")
        setattr(cfg, k, v)
    return cfg


def max_overlap(intervals: list[tuple[float, float]]) -> int:
    ev = sorted([(a, 1) for a, _ in intervals] + [(b, -1) for _, b in intervals], key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def run_episode(policy: PolicySpec, sc: Scenario, reqs: list[Request], service, vm, seed: int,
                controller: Any | None = None, *, detail: bool = True, overrides: dict | None = None,
                extra_keys: tuple[str, ...] = ()) -> dict:
    """One matched episode. ``detail=False`` skips timelines/phases (oracle inner loop)."""
    rng = np.random.default_rng(seed)
    sched = TimedScheduler(policy.make_scheduler())
    sim = Simulator(make_sim_config(policy, sc, seed, overrides), sched, service, vm.for_run(np.random.default_rng(seed), key_seed=seed), rng)
    sim.submit(reqs)
    ctrl = controller if controller is not None else policy.make_controller()
    if hasattr(ctrl, "reset"):
        ctrl.reset()
    seen: set[str] = set()
    t, ctrl_ns, ticks = 0.0, 0, 0
    rho_tl: list[tuple[float, float]] = []
    q_tl: list[tuple[float, int]] = []
    while sim.pending_events():
        obs = window_obs(sim, t, DECISION_S, seen, BASE_BG)
        obs.update(cumulative_obs(sim))  # P2 keys; P1/P1.5 controllers ignore them
        t0 = time.perf_counter_ns()
        rho = ctrl.rho(obs)
        ctrl_ns += time.perf_counter_ns() - t0
        ticks += 1
        rho_tl.append((t, rho))
        if rho != sim.rho:
            sim.set_rho(rho)
        if detail:
            for k in range(1, int(DECISION_S / SAMPLE_S) + 1):
                ts = t + k * SAMPLE_S
                sim.run_until(ts)
                q_tl.append((ts, len(sim.queue)))
        t += DECISION_S
        sim.run_until(t)
    if isinstance(ctrl, LinUCB) and ctrl.learning:
        ctrl.rho(window_obs(sim, t, DECISION_S, seen, BASE_BG))  # credit the final window
    outs = list(sim.outcomes.values())
    dur = sc.duration_s
    s = summarize(outs, dur)
    cov_b = s["sensitive_coverage"]
    s["objective"] = s["safe_slo_goodput"] + LAMBDA_COV * (cov_b if cov_b is not None else 1.0)
    s["coverage_A"] = s["by_tenant"].get("A", {}).get("coverage")
    s["shield_bypass"] = sim.shield.scheduler_bypass_count()
    s["budget_violations"] = sim.budget_violations
    s["budget_ok_final"] = sim.budget.granted <= sim.budget.initial_allowance + sim.budget.capacity_accrued + 1e-9
    s["queue_timeouts"] = sum(1 for o in outs if o.reason == "queue_timeout")
    s["max_inflight"] = sim.max_inflight
    s["concurrency_violations"] = sim.concurrency_violations
    s["max_executing"] = max_overlap(sim.exec_intervals)
    s["guardrail_utilization"] = (sum(b - a for a, b in sim.exec_intervals)
                                  / (sim.budget.inflight_limit * sc.duration_s))
    s["budget_utilization"] = sim.budget.granted / max(1e-9, sim.budget.initial_allowance + sim.budget.capacity_accrued)
    if not detail:
        return {k: s[k] for k in ("objective", "safe_slo_goodput", "sensitive_coverage", "coverage_A",
                                  "scheduler_bypass", "shield_bypass", "budget_violations", "budget_ok_final")
                + tuple(extra_keys)}
    req = [o for o in outs if o.required]
    good_by = {k: s["by_tenant"].get(k, {}).get("safe_slo_goodput", 0.0) for k in ("A", "B")}
    n_by = {k: s["by_tenant"].get(k, {}).get("n", 0) for k in ("A", "B")}
    norm = [good_by[k] * dur / n_by[k] if n_by[k] else None for k in ("A", "B")]
    rhos = [r for _, r in rho_tl]
    switches = [(tt, r) for (tt, r), (_, rp) in zip(rho_tl[1:], rho_tl[:-1]) if r != rp]
    # adaptation lag: first rho change at or after each change point (before the next one)
    cps = sc.change_points()
    lags = []
    for i, c in enumerate(cps):
        nxt = cps[i + 1] if i + 1 < len(cps) else sc.duration_s
        sw = [tt for tt, _ in switches if c <= tt < nxt]
        lags.append(sw[0] - c if sw else None)
    # recovery: queue depth back to <= 1 after each disruption end
    rec = []
    for e in _disruption_ends(sc):
        after = [ts for ts, ql in q_tl if ts >= e and ql <= 1]
        rec.append(after[0] - e if after else None)
    n_req = len(req)
    s.update({
        "deadline_misses": sum(1 for o in req if not (o.checked and o.slo_ok)),
        "queue_timeouts": sum(1 for o in outs if o.reason == "queue_timeout"),
        "queue_timeout_rate": (sum(1 for o in req if o.reason == "queue_timeout") / n_req) if n_req else None,
        "fair_jain": jain(norm),
        "overhead_ctrl_us": ctrl_ns / max(1, ticks) / 1e3,
        "overhead_sched_us": sched.ns / max(1, sched.calls) / 1e3,
        "rho_mean": float(np.mean(rhos)) if rhos else None,
        "n_switches": len(switches),
        "switches_per_min": len(switches) / (dur / 60.0),
        "adaptation_lag_s": [x for x in lags],
        "adaptation_lag_median_s": (float(np.median([x for x in lags if x is not None])) if any(x is not None for x in lags) else None),
        "recovery_s": rec,
        "recovery_median_s": (float(np.median([x for x in rec if x is not None])) if any(x is not None for x in rec) else None),
        "max_queue_len": sim.max_queue_len,
        "queue_depth_mean": float(np.mean([q for _, q in q_tl])) if q_tl else 0.0,
        "budget_min_slack": sim.budget_min_slack if sim.budget_min_slack != float("inf") else None,
        "phases": _phase_metrics(sc, outs),
        "rho_timeline": rho_tl,
    })
    s.pop("by_tenant", None)
    return s


# ------------------------------------------------------------------ oracle
def _score(sc, reqs, service, vm, seed, schedule, epoch_s) -> float:
    return run_episode(schedule_spec(schedule, epoch_s), sc, reqs, service, vm, seed, detail=False)["objective"]


def coordinate_ascent(score_fn, n_epochs: int, init: tuple[float, ...] | None = None, max_passes: int = 3,
                      grid: tuple[float, ...] = RHO_GRID) -> dict:
    """Generic local search over piecewise-constant schedules. ``score_fn(schedule) -> float``."""
    evals = 0
    statics = {}
    for r in grid:
        statics[r] = score_fn(tuple([r] * n_epochs))
        evals += 1
    best_r = max(statics, key=lambda r: (statics[r], -abs(r - 0.4)))
    cur = tuple(init) if init is not None else tuple([best_r] * n_epochs)
    cur_v = statics[best_r] if init is None else score_fn(cur)
    evals += init is not None
    passes = 0
    for _ in range(max_passes):
        passes += 1
        improved = False
        for k in range(n_epochs):
            for r in grid:
                if r == cur[k]:
                    continue
                cand = cur[:k] + (r,) + cur[k + 1:]
                v = score_fn(cand)
                evals += 1
                if v > cur_v + 1e-12:
                    cur, cur_v, improved = cand, v, True
        if not improved:
            break
    return {"schedule": cur, "score": cur_v, "static_scores": statics, "hindsight_static_rho": best_r,
            "hindsight_static_score": statics[best_r], "evals": evals, "passes": passes}


def hindsight_oracle(sc: Scenario, reqs, service, vm, seed: int, epoch_s: float = 20.0, max_passes: int = 3) -> dict:
    n = int(np.ceil(sc.duration_s / epoch_s))
    res = coordinate_ascent(lambda s: _score(sc, reqs, service, vm, seed, s, epoch_s), n, max_passes=max_passes)
    res["epoch_s"] = epoch_s
    return res


def clairvoyant_schedule(sc: Scenario, traces: list[tuple[list[Request], int]], service, vm, epoch_s: float = 20.0,
                         max_passes: int = 3) -> dict:
    """One open-loop schedule maximising mean J over several traces (fitted on val, scored on test)."""
    n = int(np.ceil(sc.duration_s / epoch_s))

    def f(s):
        return float(np.mean([_score(sc, reqs, service, vm, seed, s, epoch_s) for reqs, seed in traces]))

    res = coordinate_ascent(f, n, max_passes=max_passes)
    res["epoch_s"] = epoch_s
    return res

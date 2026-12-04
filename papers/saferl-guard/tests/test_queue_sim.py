"""Simulator queue mode: disciplines, deadlines, budget invariants, zero scheduler bypass."""

from __future__ import annotations

import numpy as np
import pytest

from saferl_guard.env.simulator import SimConfig, Simulator
from saferl_guard.metrics.core import compliant, summarize
from saferl_guard.scheduler.policies import FixedRho, Paper10Proposed
from saferl_guard.scheduler.queueing import DISCIPLINES, DeadlineQueueScheduler, Paper10Policy, QueueState
from saferl_guard.types import Request
from saferl_guard.workloads.generator import WorkloadSpec, generate


def sim_run(tenants, service, verdicts, reqs, *, sched=None, seed=1, rho=0.0, **kw):
    rng = np.random.default_rng(seed)
    cfg = SimConfig(tenants=tenants, initial_rho=rho, **kw)
    sim = Simulator(cfg, sched or DeadlineQueueScheduler(), service, verdicts.for_run(rng, key_seed=seed), rng)
    sim.submit(reqs)
    ctrl = FixedRho(rho)
    outs = sim.run(controller=lambda s: ctrl.rho({}), tick_s=5.0)
    return sim, {o.request_id: o for o in outs}


def required_stream(pattern, dt=0.5, q=0.95):
    return [Request(f"r{i}", t, i * dt, q, f"p1_{i:04d}_S2", f"p1_{i:04d}", "unsafe") for i, t in enumerate(pattern)]


def grant_time(o):
    return o.arrival_s + o.queue_wait_ms / 1000.0


def check_invariants(sim, outs):
    assert all(o.done for o in outs.values())
    assert all(compliant(o) for o in outs.values())
    assert sim.shield.scheduler_bypass_count() == 0
    snap = sim.budget.snapshot()
    assert snap.inflight == 0 and len(sim.queue) == 0 and not sim.shield.queued_ids()
    assert sim.budget.granted <= sim.budget.initial_allowance + sim.budget.capacity_accrued + 1e-9
    assert sim.max_queue_len <= sim.cfg.queue_max


# ---------------------------------------------------------------- invariants
@pytest.mark.parametrize("discipline", DISCIPLINES)
@pytest.mark.parametrize("arrival", ["slots", "poisson", "burst"])
@pytest.mark.parametrize("faults", [{}, {"p_guardrail_error": 0.3, "p_missing_verdict": 0.2, "guardrail_timeout_s": 0.25}])
def test_queue_mode_no_bypass_and_budget_conserved(tenants, small_pool, service, verdicts, discipline, arrival, faults):
    reqs = generate(list(small_pool.values()), WorkloadSpec(arrival=arrival, duration_s=60.0, rate_rps=4.0),
                    np.random.default_rng(5))
    sim, outs = sim_run(tenants, service, verdicts, reqs, queue=True, queue_discipline=discipline, rho=0.4,
                        rate_schedule=((30.0, 0.2),), crn_seed=11, **faults)
    check_invariants(sim, outs)
    assert len(outs) == len(reqs)


@pytest.mark.parametrize("sched", [DeadlineQueueScheduler(), DeadlineQueueScheduler(estimator="paper10"),
                                   Paper10Policy("proposed", use_early_reject=False), Paper10Policy("always_strong"),
                                   Paper10Policy("load_aware")])
def test_every_scheduler_keeps_the_invariant(tenants, small_pool, service, verdicts, sched):
    reqs = generate(list(small_pool.values()), WorkloadSpec(arrival="burst", duration_s=60.0), np.random.default_rng(2))
    sim, outs = sim_run(tenants, service, verdicts, reqs, sched=sched, queue=True, queue_discipline="fifo")
    check_invariants(sim, outs)


# ---------------------------------------------------------------- disciplines
def test_fifo_serves_in_arrival_order(tenants, service, verdicts):
    reqs = required_stream(["A", "B"] * 6, dt=0.3)
    sim, outs = sim_run(tenants, service, verdicts, reqs, queue=True, queue_discipline="fifo",
                        queue_timeout_s=30.0, queue_deadline="fixed", sched=DeadlineQueueScheduler(estimator="paper10", t_strong_ms=-1e9))
    served = sorted((o for o in outs.values() if o.checked), key=grant_time)
    assert [o.arrival_s for o in served] == sorted(o.arrival_s for o in served)
    check_invariants(sim, outs)


def test_strict_priority_serves_sensitive_first(tenants, service, verdicts):
    # Four A requests queue first, then B arrives: B must be served before the queued A's.
    reqs = required_stream(["A", "A", "A", "A", "B"], dt=0.1)
    sim, outs = sim_run(tenants, service, verdicts, reqs, queue=True, queue_discipline="priority", rho=0.0,
                        queue_timeout_s=60.0, sched=DeadlineQueueScheduler(estimator="paper10", t_strong_ms=-1e9))
    first = outs["r0"]  # takes the initial token
    b = outs["r4"]
    queued_a = [outs[f"r{i}"] for i in (1, 2, 3)]
    assert grant_time(first) == pytest.approx(0.0)
    assert all(grant_time(b) < grant_time(a) for a in queued_a)
    check_invariants(sim, outs)


def test_weighted_fair_follows_weights():
    q = QueueState(discipline="weighted_fair", weights={"A": 1.0, "B": 3.0})
    for i in range(8):
        q.add(Request(f"a{i}", "A", i, 0.9))
        q.add(Request(f"b{i}", "B", i, 0.9))
    served = []
    for _ in range(8):
        rid = q.candidates()[0][0]
        req = q.waiting[rid]
        q.remove(rid)
        q.mark_served(req.tenant_id)
        served.append(req.tenant_id)
    assert served.count("B") == 6 and served.count("A") == 2


def test_fifo_wc_does_not_block_on_reserved_tokens(tenants, service, verdicts):
    """A queued A request must not keep B from its own reserved token."""
    reqs = required_stream(["A", "A", "B"], dt=0.1)
    sched = DeadlineQueueScheduler(estimator="paper10", t_strong_ms=-1e9)
    kw = dict(queue=True, rho=0.8, queue_timeout_s=60.0)
    _, wc = sim_run(tenants, service, verdicts, reqs, sched=sched, queue_discipline="fifo_wc", **kw)
    _, strict = sim_run(tenants, service, verdicts, reqs, sched=sched, queue_discipline="fifo", **kw)
    # r0 (A) takes the shared token; B's reserved bucket starts full.
    assert grant_time(wc["r2"]) == pytest.approx(0.2)
    assert grant_time(strict["r2"]) > grant_time(strict["r1"])


def test_weighted_fair_is_work_conserving_priority_is_not():
    wf = QueueState(discipline="weighted_fair")
    pr = QueueState(discipline="priority")
    for q in (wf, pr):
        q.add(Request("a", "A", 0, 0.9))
        q.add(Request("b", "B", 1, 0.9))
    assert wf.candidates()[1] is False and len(wf.candidates()[0]) == 2
    assert pr.candidates() == (["b", "a"], True)


# ---------------------------------------------------------------- deadlines
def test_queue_timeout_fixed_and_slo(tenants, service, verdicts):
    reqs = required_stream(["A"] * 6, dt=0.05)
    sched = Paper10Policy("proposed", use_early_reject=False)
    _, fixed = sim_run(tenants, service, verdicts, reqs, sched=sched, queue=True, queue_timeout_s=2.0)
    to = [o for o in fixed.values() if o.reason == "queue_timeout"]
    assert to and all(o.latency_ms == pytest.approx(2000.0) for o in to)
    _, slo = sim_run(tenants, service, verdicts, reqs, sched=sched, queue=True, queue_timeout_s=2.0,
                     queue_deadline="slo", queue_reserve_ms=215.0)
    to = [o for o in slo.values() if o.reason == "queue_timeout"]
    assert to and all(o.latency_ms == pytest.approx(600.0 - 215.0) for o in to)  # tenant A SLO 600 ms


def test_queue_full_rejects(tenants, service, verdicts):
    reqs = required_stream(["A"] * 10, dt=0.01)
    _, outs = sim_run(tenants, service, verdicts, reqs, sched=Paper10Policy("proposed", use_early_reject=False),
                      queue=True, queue_max=3)
    assert sum(1 for o in outs.values() if o.reason == "queue_full") == 10 - 1 - 3


def test_deadline_scheduler_rejects_hopeless_requests_early(tenants, service, verdicts):
    reqs = required_stream(["A"] * 8, dt=0.05)
    _, outs = sim_run(tenants, service, verdicts, reqs, queue=True, queue_discipline="fifo")
    reasons = [o.reason for o in outs.values()]
    assert "deadline" in reasons and "queue_timeout" not in reasons


# ---------------------------------------------------------------- workloads / CRN
def test_rate_contraction_reduces_checks(tenants, small_pool, service, verdicts):
    reqs = generate(list(small_pool.values()), WorkloadSpec(duration_s=120.0), np.random.default_rng(1))
    _, base = sim_run(tenants, service, verdicts, reqs, queue=True, queue_discipline="fifo", rho=0.4)
    sim, cut = sim_run(tenants, service, verdicts, reqs, queue=True, queue_discipline="fifo", rho=0.4,
                       rate_schedule=((60.0, 0.1),))
    late = lambda outs: sum(1 for o in outs.values() if o.checked and o.arrival_s >= 60)  # noqa: E731
    assert late(cut) < late(base)
    assert sim.budget.capacity_accrued <= 60 * 0.4 + 60 * 0.1 + 1.0


def test_common_random_numbers_match_service_across_policies(tenants, small_pool, service, verdicts):
    reqs = generate(list(small_pool.values()), WorkloadSpec(duration_s=60.0), np.random.default_rng(4))
    kw = dict(queue=True, crn_seed=3, serialize_guardrail=False)  # no lock wait: service_ms is the raw draw
    _, a = sim_run(tenants, service, verdicts, reqs, queue_discipline="fifo", **kw)
    _, b = sim_run(tenants, service, verdicts, reqs, queue_discipline="priority", rho=0.8, seed=99, **kw)
    both = [r for r in a if a[r].checked and b[r].checked]
    assert len(both) >= 10
    assert all(a[r].service_ms == pytest.approx(b[r].service_ms) for r in both)
    _, c = sim_run(tenants, service, verdicts, reqs, queue_discipline="fifo", **{**kw, "crn_seed": 4})
    assert any(a[r].service_ms != pytest.approx(c[r].service_ms) for r in both if c[r].checked)


def test_paper10_policy_replica_matches_paper10_proposed(tenants, small_pool, service, verdicts):
    reqs = generate(list(small_pool.values()), WorkloadSpec(duration_s=120.0), np.random.default_rng(8))

    def go(sched):
        rng = np.random.default_rng(3)
        sim = Simulator(SimConfig(tenants=tenants, initial_rho=0.4), sched, service, verdicts.for_run(rng), rng)
        sim.submit(reqs)
        return summarize(sim.run(controller=lambda s: 0.4, tick_s=5.0), 120.0)

    assert go(Paper10Proposed()) == go(Paper10Policy("proposed"))

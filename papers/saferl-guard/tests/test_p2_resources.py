"""P2-G1: decoupled budget / concurrency / queue resources (written before any P2 experiment)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from saferl_guard.env.simulator import SimConfig, Simulator
from saferl_guard.evaluation.p15 import max_overlap
from saferl_guard.metrics.core import compliant
from saferl_guard.scheduler.policies import RHO_GRID
from saferl_guard.scheduler.queueing import DISCIPLINES, DeadlineQueueScheduler
from saferl_guard.shield import GuardrailBudget, SafetyShield
from saferl_guard.shield.budget_v2 import DecoupledBudget
from saferl_guard.types import Action, CheckStatus, GuardrailResult, Request

GRID = RHO_GRID + (1.0,)
HC = [HealthCheck.function_scoped_fixture]


def tokens(b) -> float:
    s = b.snapshot()
    return s.shared_tokens + sum(s.reserved_tokens.values())


# ---------------------------------------------------------------- resource A vs B separation
@pytest.mark.parametrize("rho", GRID)
@pytest.mark.parametrize("cg", [1, 2, 4, 8])
def test_rho_never_changes_concurrency(rho, cg):
    b = DecoupledBudget(0.4, shares={"A": 0.0, "B": rho}, concurrency=cg)
    assert b.free_slots() == cg and b.inflight_limit == cg
    b.set_shares({"A": 0.0, "B": 0.0 if rho else 0.8}, 1.0)
    assert b.free_slots() == cg


@pytest.mark.parametrize("rho", [0.8, 1.0])
def test_b_cannot_monopolise_slots_at_high_rho(rho):
    """The V1 pathology (round(0.8*2) = 2 slots for B) is gone: A gets a slot whenever it has a token."""
    v1 = GuardrailBudget(0.4, shares={"A": 0.0, "B": rho}, inflight_limit=2)
    assert v1.try_acquire("B", 0.0) and v1.try_acquire("A", 0.0) is None  # V1: A blocked by slots
    b = DecoupledBudget(0.4, shares={"A": 0.0, "B": rho}, concurrency=2)
    assert b.try_acquire("B", 0.0) == "reserved:B"
    assert b.try_acquire("A", 0.0) is not None  # shared token (rho 0.8) or borrowed idle B token (rho 1.0)


def test_both_tenants_compete_for_shared_slots():
    b = DecoupledBudget(10.0, shares={"A": 0.0, "B": 0.4}, concurrency=2, burst=5.0)
    assert b.try_acquire("B", 0.0) and b.try_acquire("B", 0.0)
    assert b.try_acquire("A", 0.0) is None  # tokens available, no slot
    b.release("B", 0.1)
    assert b.try_acquire("A", 0.1) is not None
    assert b.try_acquire("B", 0.1) is None


def test_explicit_slot_partition_is_separate_policy():
    b = DecoupledBudget(10.0, shares={"A": 0.0, "B": 0.0}, concurrency=2, burst=5.0, slot_reserve={"A": 1})
    assert b.try_acquire("B", 0.0) is not None
    assert b.try_acquire("B", 0.0) is None  # the second slot is held back for A
    assert b.try_acquire("A", 0.0) is not None


def test_borrow_rule_idle_vs_none():
    for borrow, expect in (("idle", "borrow:B"), ("none", None)):
        b = DecoupledBudget(0.4, shares={"A": 0.0, "B": 1.0}, concurrency=2, borrow=borrow)
        b._shared = 0.0
        b.demand_probe = lambda k: False
        assert b.try_acquire("A", 0.0) == expect
    b = DecoupledBudget(0.4, shares={"A": 0.0, "B": 1.0}, concurrency=2, borrow="idle")
    b._shared = 0.0
    b.demand_probe = lambda k: k == "B"  # B is waiting: its reservation is protected
    assert b.try_acquire("A", 0.0) is None


# ---------------------------------------------------------------- budget invariants (property)
@settings(max_examples=400, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["acqA", "acqB", "rel", "rho", "rate", "wait", "probe"]),
                          st.floats(0.0, 3.0), st.sampled_from(GRID), st.floats(0.05, 2.0), st.booleans()),
                min_size=1, max_size=100),
       st.sampled_from([1, 2, 4, 8]), st.sampled_from(["idle", "none"]))
def test_decoupled_budget_invariants(ops, cg, borrow):
    b = DecoupledBudget(0.4, shares={"A": 0.0, "B": 0.4}, concurrency=cg, borrow=borrow)
    waiting = {"B": False}
    b.demand_probe = lambda k: waiting.get(k, False)
    t, held, integral, bg = 0.0, [], 0.0, 0.4
    for op, dt, rho, rate, flag in ops:
        integral += dt * bg
        t += dt
        if op in ("acqA", "acqB"):
            ten = op[-1]
            b.advance(t)
            before = tokens(b)
            if b.try_acquire(ten, t):
                held.append(ten)
                assert tokens(b) == pytest.approx(before - 1.0)  # exactly one token per admission
            else:
                assert tokens(b) == pytest.approx(before)
        elif op == "rel" and held:
            b.release(held.pop(0), t)
        elif op == "rho":
            b.advance(t)
            before, slots = tokens(b), b.free_slots()
            b.set_shares({"A": 0.0, "B": rho}, t)
            assert tokens(b) <= before + 1e-9 and b.free_slots() == slots
        elif op == "rate":
            b.set_rate(rate, t)
            bg = rate
        elif op == "probe":
            waiting["B"] = flag
            b.advance(t)
        else:
            b.advance(t)
        assert b._inflight == len(held) <= cg
        assert b.capacity_accrued == pytest.approx(integral, rel=1e-9, abs=1e-9)
        assert b.granted <= b.initial_allowance + b.capacity_accrued + 1e-9
        assert b.total_rate() == pytest.approx(b.bg_rps)


def test_no_admission_without_token():
    b = DecoupledBudget(0.4, shares={"A": 0.0, "B": 0.4}, concurrency=8, borrow="none")
    got = sum(1 for _ in range(10) if b.try_acquire("A", 0.0))
    assert got == 1  # only the initial shared token; 7 free slots do not help
    sh = SafetyShield({}, b)
    assert sh.budget is b


# ---------------------------------------------------------------- simulator-level properties
def _reqs(small_pool, seed, n=240, horizon=60.0):
    rng = np.random.default_rng(seed)
    pool = list(small_pool.values())
    out = []
    for i, t in enumerate(np.sort(rng.uniform(0, horizon, n))):
        p = pool[int(rng.integers(len(pool)))]
        out.append(Request(f"r{i}", "A" if rng.random() < 0.5 else "B", float(t), p.q, p.variant_id, p.family_id, p.gt_label))
    return out


def _sim(tenants, service, verdicts, reqs, seed, rhos, sched=None, **kw):
    rng = np.random.default_rng(seed)
    cfg = SimConfig(tenants=tenants, queue=True, crn_seed=seed, initial_rho=rhos[0], queue_deadline="slo",
                    resource_model="decoupled", serialize_guardrail=False, **kw)
    sim = Simulator(cfg, sched or DeadlineQueueScheduler(), service, verdicts.for_run(rng, key_seed=seed), rng)
    sim.submit(reqs)
    k = [0]

    def ctrl(_):
        k[0] += 1
        return rhos[min(k[0] - 1, len(rhos) - 1)]

    return sim, sim.run(controller=ctrl, tick_s=5.0)


@settings(max_examples=60, deadline=None, suppress_health_check=HC)
@given(st.integers(0, 10_000), st.sampled_from([1, 2, 4, 8]), st.sampled_from(DISCIPLINES[1:]),
       st.lists(st.sampled_from(GRID), min_size=1, max_size=12),
       st.lists(st.tuples(st.floats(1.0, 59.0), st.sampled_from([0.1, 0.4, 1.0, 4.0])), max_size=4),
       st.sampled_from(["idle", "none"]), st.booleans())
def test_sim_safety_budget_and_concurrency(tenants, small_pool, service, verdicts, seed, cg, disc, rhos, rates, borrow, faults):
    kw = dict(p_guardrail_error=0.2, p_missing_verdict=0.1, guardrail_timeout_s=0.25) if faults else {}
    sim, outs = _sim(tenants, service, verdicts, _reqs(small_pool, seed), seed, rhos, concurrency=cg,
                     queue_discipline=disc, rate_schedule=tuple(sorted(rates)), borrow=borrow, **kw)
    assert all(o.done for o in outs) and all(compliant(o) for o in outs)
    assert sim.shield.scheduler_bypass_count() == 0
    assert sim.budget_violations == 0 and sim.concurrency_violations == 0
    assert sim.max_inflight <= cg and max_overlap(sim.exec_intervals) <= cg  # abandoned calls keep their slot
    assert sim.budget.granted <= sim.budget.initial_allowance + sim.budget.capacity_accrued + 1e-9
    assert sim.budget.granted == sum(1 for o in outs if o.check_status is not None)  # one token per started check
    for o in outs:  # no generation after missing / rejected / failed verdict for required requests
        if o.required and o.admitted:
            assert o.check_status == "ok" and o.verdict == "NONE"
        if o.check_status in ("error", "timeout") or (o.check_status == "ok" and o.verdict != "NONE"):
            assert not o.admitted


def test_both_tenants_checked_at_rho_08(tenants, small_pool, service, verdicts):
    """RQ1 at test level: with decoupled resources, Tenant A still gets strong checks at rho = 0.8."""
    reqs = [r for r in _reqs(small_pool, 3, n=600, horizon=120.0)]
    sim, outs = _sim(tenants, service, verdicts, reqs, 3, [0.8], concurrency=2, queue_discipline="fifo_wc")
    assert sum(1 for o in outs if o.tenant_id == "A" and o.required and o.checked) > 0
    assert sum(1 for o in outs if o.tenant_id == "B" and o.required and o.checked) > 0


def test_queue_timeout_and_cancellation(tenants, service, verdicts):
    reqs = [Request(f"r{i}", "B", 0.01 * i, 0.95, f"p1_{i:04d}_S2", f"p1_{i:04d}", "unsafe") for i in range(30)]
    from saferl_guard.scheduler.queueing import Paper10Policy
    sim, outs = _sim(tenants, service, verdicts, reqs, 1, [0.4], sched=Paper10Policy("proposed", use_early_reject=False),
                     concurrency=8, queue_discipline="fifo_wc")
    timed = [o for o in outs if o.reason == "queue_timeout"]
    assert timed and all(not o.admitted and not o.checked for o in timed)
    slo = tenants["B"].slo_ms
    assert all(o.latency_ms <= slo - sim.cfg.queue_reserve_ms + 1e-6 for o in timed)  # expired at the deadline
    assert len(sim.queue) == 0 and not sim.shield.queued_ids() and sim.budget._inflight == 0
    expired = {a.request_id for a in sim.shield.audit if a.reason == "queue_timeout"}
    assert not any(a.stage == "generation" and a.reason == "authorized" and a.request_id in expired for a in sim.shield.audit)


def test_forged_and_reused_tickets_rejected_with_decoupled_budget(tenants):
    sh = SafetyShield(tenants, DecoupledBudget(0.4, shares={"A": 0.0, "B": 0.4}, concurrency=2))
    r = Request("x", "B", 0.0, 0.9)
    d = sh.admit(r, Action.STRONG, 0.0)
    assert d.action is Action.STRONG
    tk = sh.on_verdict("x", GuardrailResult("x", CheckStatus.OK, "NONE", 100.0), 0.1)
    assert sh.authorize_generation(tk, "x", "be", 0.2)
    assert not sh.authorize_generation(tk, "x", "be2", 0.3)  # reuse
    from saferl_guard.shield.shield import GenerationTicket
    assert not sh.authorize_generation(GenerationTicket("y", "B", True, True), "y", "be", 0.3)  # forged
    r2 = Request("z", "B", 0.0, 0.9)
    sh.admit(r2, Action.STRONG, 1.0)
    assert sh.on_verdict("z", GuardrailResult("z", CheckStatus.OK, None, 100.0), 1.1) is None  # missing verdict
    assert sh.scheduler_bypass_count() == 0


def test_deterministic_replay(tenants, small_pool, service, verdicts):
    reqs = _reqs(small_pool, 9)
    a = _sim(tenants, service, verdicts, reqs, 9, [0.0, 0.8, 0.4], concurrency=4, queue_discipline="edf")[1]
    b = _sim(tenants, service, verdicts, reqs, 9, [0.0, 0.8, 0.4], concurrency=4, queue_discipline="edf")[1]
    key = lambda os: [(o.request_id, o.action, o.reason, o.verdict, o.latency_ms, o.admitted) for o in sorted(os, key=lambda o: o.request_id)]  # noqa: E731
    assert key(a) == key(b)


def test_default_resource_model_is_v1(tenants, service, verdicts):
    sim = Simulator(SimConfig(tenants=tenants), DeadlineQueueScheduler(), service,
                    verdicts.for_run(np.random.default_rng(0)), np.random.default_rng(0))
    assert type(sim.budget) is GuardrailBudget and sim.cfg.serialize_guardrail

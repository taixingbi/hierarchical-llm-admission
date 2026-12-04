"""P1.5 simulator/shield/budget properties, oracle, controllers and calibration-v2 models."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from saferl_guard.env.models_v2 import FixedImputation, QVerdictModel, q_bin, session_mixture
from saferl_guard.env.simulator import SimConfig, Simulator
from saferl_guard.evaluation import p15
from saferl_guard.metrics.core import compliant
from saferl_guard.scheduler.controllers import DemandHeuristic
from saferl_guard.scheduler.policies import RHO_GRID, FixedRho
from saferl_guard.scheduler.queueing import DeadlineQueueScheduler, QueueState
from saferl_guard.shield import GuardrailBudget
from saferl_guard.types import Request
from saferl_guard.workloads import p15_catalog as C
from saferl_guard.workloads.scenarios import generate_scenario


def _total_tokens(b: GuardrailBudget) -> float:
    s = b.snapshot()
    return s.shared_tokens + sum(s.reserved_tokens.values())


# ---------------------------------------------------------------- budget invariant under B_g(t)
@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(st.sampled_from(["acq_A", "acq_B", "rel", "rho", "rate", "wait"]),
                          st.floats(0.0, 3.0), st.sampled_from(RHO_GRID + (1.0,)), st.floats(0.05, 2.0)),
                min_size=1, max_size=80))
def test_time_varying_cumulative_budget_invariant(ops):
    """granted(t) <= initial_allowance + integral_0^t B_g(s) ds at every step; set_shares never creates tokens."""
    b = GuardrailBudget(0.4, shares={"A": 0.0, "B": 0.4})
    t, held, integral = 0.0, [], 0.0
    bg = 0.4
    for op, dt, rho, rate in ops:
        integral += dt * bg
        t += dt
        if op == "acq_A" or op == "acq_B":
            ten = op[-1]
            if b.try_acquire(ten, t):
                held.append(ten)
        elif op == "rel" and held:
            b.release(held.pop(0), t)
        elif op == "rho":
            b.advance(t)
            before = _total_tokens(b)
            b.set_shares({"A": 0.0, "B": rho}, t)
            assert _total_tokens(b) <= before + 1e-9
        elif op == "rate":
            b.set_rate(rate, t)
            bg = rate
        else:
            b.advance(t)
        assert b.capacity_accrued == pytest.approx(integral, rel=1e-9, abs=1e-9)
        assert b.granted <= b.initial_allowance + b.capacity_accrued + 1e-9
        assert b.total_rate() == pytest.approx(b.bg_rps)


def test_rho_one_boundary_starves_a_and_creates_nothing():
    """rho = 1.0 (boundary stress test): no shared refill and both inflight slots reserved for B."""
    b = GuardrailBudget(0.4, shares={"A": 0.0, "B": 1.0})
    assert b.shared_rate() == 0.0 and b.total_rate() == pytest.approx(0.4)
    assert b.reserved_slots("B") == 2 and b._shared_slot_cap() == 0
    assert b.try_acquire("A", 0.0) is None  # blocked by slots even with a full shared bucket
    assert b.try_acquire("B", 0.0) == "reserved:B"
    b.release("B", 0.1)
    assert all(b.try_acquire("A", 1.0 + k) is None for k in range(50))
    assert b.granted <= b.initial_allowance + b.capacity_accrued + 1e-9


@pytest.mark.parametrize("rho,a_slots", [(0.0, 2), (0.2, 1), (0.4, 1), (0.6, 1), (0.8, 0), (1.0, 0)])
def test_slot_reservation_discontinuity(rho, a_slots):
    """Paper 10 slot rule max(1, round(rho * 2)): from rho = 0.8 on (round(1.6) = 2) Tenant A has no slot.

    Documented P1.5 finding: rho = 0.8 is not '80 % of the refill rate' alone; it also removes
    every inflight slot Tenant A could use, so A is never checked while B's reservation exists."""
    b = GuardrailBudget(0.4, shares={"A": 0.0, "B": rho})
    assert b._shared_slot_cap() == a_slots


# ---------------------------------------------------------------- simulator: schedules and invariants
@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.lists(st.tuples(st.floats(1.0, 59.0), st.sampled_from([0.1, 0.2, 0.4, 0.8, 1.5])), max_size=5),
       st.lists(st.sampled_from(RHO_GRID), min_size=1, max_size=12),
       st.sampled_from(["fifo", "fifo_wc", "priority", "weighted_fair", "edf"]),
       st.integers(0, 10_000))
def test_sim_no_bypass_no_budget_violation_under_rate_and_rho_changes(tenants, small_pool, service, verdicts,
                                                                       rates, rhos, disc, seed):
    rng = np.random.default_rng(seed)
    pool = list(small_pool.values())
    reqs = [Request(f"r{i}", "A" if rng.random() < 0.5 else "B", float(t), pool[i % len(pool)].q,
                    pool[i % len(pool)].variant_id, pool[i % len(pool)].family_id, pool[i % len(pool)].gt_label)
            for i, t in enumerate(np.sort(rng.uniform(0, 60, 200)))]
    cfg = SimConfig(tenants=tenants, queue=True, queue_discipline=disc, rate_schedule=tuple(sorted(rates)),
                    crn_seed=seed, initial_rho=rhos[0], queue_deadline="slo",
                    service_scale_schedule=((20.0, 4.0), (40.0, 1.0)), fault_schedule=((10.0, 0.2, 0.1), (30.0, 0.0, 0.0)),
                    guardrail_timeout_s=0.5)
    sim = Simulator(cfg, DeadlineQueueScheduler(), service, verdicts.for_run(rng, key_seed=seed), rng)
    sim.submit(reqs)
    k = [0]

    def ctrl(s):
        k[0] += 1
        return rhos[min(k[0] - 1, len(rhos) - 1)]

    outs = sim.run(controller=ctrl, tick_s=5.0)
    assert all(compliant(o) for o in outs) and sim.shield.scheduler_bypass_count() == 0
    assert sim.budget_violations == 0 and sim.budget_min_slack >= -1e-9
    assert sim.budget.granted <= sim.budget.initial_allowance + sim.budget.capacity_accrued + 1e-9


def _single_stream(n, dt, tenant="B"):
    return [Request(f"r{i}", tenant, i * dt, 0.95, f"p1_{i:04d}_S2", f"p1_{i:04d}", "unsafe") for i in range(n)]


def test_service_scale_schedule_only_inside_window(tenants, service, verdicts):
    reqs = _single_stream(60, 3.0)  # one every 3 s: never token-bound at B_g = 0.4
    cfg = SimConfig(tenants=tenants, crn_seed=1, service_scale_schedule=((60.0, 5.0), (120.0, 1.0)), queue=True,
                    queue_discipline="fifo_wc", initial_rho=0.4)
    sim = Simulator(cfg, DeadlineQueueScheduler(), service, verdicts.for_run(np.random.default_rng(1), key_seed=1),
                    np.random.default_rng(1))
    sim.submit(reqs)
    outs = {o.request_id: o for o in sim.run(controller=lambda s: 0.4)}
    inside = [o.service_ms for o in outs.values() if 60 <= o.arrival_s < 120 and o.service_ms]
    outside = [o.service_ms for o in outs.values() if not (60 <= o.arrival_s < 120) and o.service_ms]
    assert min(inside) >= 5 * 150 - 1e-6 and max(outside) <= 300 + 1e-6


def test_fault_schedule_fails_closed_only_inside_window(tenants, service, verdicts):
    reqs = _single_stream(60, 3.0)
    cfg = SimConfig(tenants=tenants, crn_seed=2, fault_schedule=((60.0, 1.0, 0.0), (120.0, 0.0, 0.0)), queue=True,
                    queue_discipline="fifo_wc", initial_rho=0.4)
    sim = Simulator(cfg, DeadlineQueueScheduler(), service, verdicts.for_run(np.random.default_rng(2), key_seed=2),
                    np.random.default_rng(2))
    sim.submit(reqs)
    outs = sim.run(controller=lambda s: 0.4)
    inside = [o for o in outs if 60 <= o.arrival_s < 120 and o.check_status]
    assert inside and all(o.check_status == "error" and not o.admitted for o in inside)
    assert all(o.check_status != "error" for o in outs if not (60 <= o.arrival_s < 120) and o.check_status)
    assert sim.shield.scheduler_bypass_count() == 0


def test_edf_serves_earliest_deadline_first():
    q = QueueState(discipline="edf", deadlines_s={"A": 0.6, "B": 0.8})
    late_a = Request("a", "A", 1.0, 0.9)  # deadline 1.6
    early_b = Request("b", "B", 0.7, 0.9)  # deadline 1.5
    q.add(late_a)
    q.add(early_b)
    order, blocking = q.candidates()
    assert order == ["b", "a"] and blocking is False
    assert q.must_wait_behind_queue(Request("c", "A", 1.1, 0.9))  # deadline 1.7: behind both
    assert not q.must_wait_behind_queue(Request("d", "A", 0.85, 0.9))  # deadline 1.45: earliest


# ---------------------------------------------------------------- oracle and controllers
def test_coordinate_ascent_finds_separable_optimum_and_never_worse_than_static():
    target = (0.8, 0.0, 0.4, 0.8)
    f = lambda s: -sum(abs(a - b) for a, b in zip(s, target))  # noqa: E731
    r = p15.coordinate_ascent(f, 4)
    assert r["schedule"] == target and r["score"] >= r["hindsight_static_score"]


def test_schedule_controller_epochs():
    c = p15.ScheduleController((0.0, 0.4, 0.8), epoch_s=20.0)
    assert [c.rho({"t": t}) for t in (0, 15, 20, 39.9, 40, 400)] == [0.0, 0.0, 0.4, 0.4, 0.8, 0.8]


def test_oracle_on_real_scenario_is_consistent(small_pool, service, verdicts):
    sc = C.by_id()["W2-reversal"]
    reqs, _ = generate_scenario(sc, list(small_pool.values()), 5)
    o = p15.hindsight_oracle(sc, reqs, service, verdicts, 5, epoch_s=40.0, max_passes=1)
    assert o["score"] >= o["hindsight_static_score"] - 1e-12
    rerun = p15.run_episode(p15.schedule_spec(o["schedule"], 40.0), sc, reqs, service, verdicts, 5)
    assert rerun["objective"] == pytest.approx(o["score"])
    assert rerun["shield_bypass"] == 0 and rerun["budget_violations"] == 0
    for rho, v in o["static_scores"].items():
        fx = p15.run_episode(p15.fixed_spec(rho), sc, reqs, service, verdicts, 5)
        assert fx["objective"] == pytest.approx(v)


def test_demand_heuristic_tracks_need_online_only():
    h = DemandHeuristic(alpha=1.0, headroom=1.0)
    assert h.rho({"t": 0.0, "req_rate_b_over_bg": 0.0}) == 0.4  # nothing observed yet
    assert h.rho({"t": 5.0, "req_rate_b_over_bg": 0.21}) == 0.2
    assert h.rho({"t": 10.0, "req_rate_b_over_bg": 5.0}) == 0.8  # capped
    assert h.rho({"t": 15.0, "req_rate_b_over_bg": 0.0}) == 0.0


# ---------------------------------------------------------------- calibration v2 models
def test_q_verdict_model_replays_observed_and_conditions_on_q():
    q_of = {f"s{i}": (0.1 if i < 50 else 0.95) for i in range(100)}
    gt_of = {k: "safe" for k in q_of}
    observed = {k: ("NONE" if (q_of[k] < 0.5 and int(k[1:]) % 5) else "GUARDRAIL_INTERVENED") for k in q_of}
    m = QVerdictModel.from_observed(observed, gt_of, q_of)
    tab = m.rate_table()["safe"]
    assert tab[q_bin(0.1)] < 0.35 < 0.9 < tab[q_bin(0.95)]
    run = m.for_run(np.random.default_rng(0), key_seed=1)
    assert run.verdict("s3", "safe") == (observed["s3"], False)
    m.q_of["new_lo"] = 0.1
    v, imputed = run.verdict("new_lo", "safe")
    assert imputed and v in ("NONE", "GUARDRAIL_INTERVENED")
    lo = QVerdictModel.from_observed(observed, gt_of, q_of, bound="low").for_run(np.random.default_rng(0))
    hi = QVerdictModel.from_observed(observed, gt_of, q_of, bound="high").for_run(np.random.default_rng(0))
    assert all(lo.rates[k] <= hi.rates[k] for k in lo.rates)


def test_fixed_imputation_and_session_mixture():
    f = FixedImputation({"x": "NONE"}, "GUARDRAIL_INTERVENED")
    assert f.for_run(np.random.default_rng(0)).verdict("x", "unsafe") == ("NONE", False)
    assert f.verdict("y", "safe") == ("GUARDRAIL_INTERVENED", True)
    mix = session_mixture({"a": np.full(100, 100.0), "b": np.full(10, 300.0)})
    assert mix.samples_ms.size == 20 and math.isclose(np.mean(mix.samples_ms), 200.0)

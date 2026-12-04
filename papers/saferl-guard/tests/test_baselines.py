"""Controllers, runner and paired statistics."""

from __future__ import annotations

import numpy as np
import pytest

from saferl_guard.evaluation import runner as R
from saferl_guard.evaluation.stats import bootstrap_ci, holm, paired, wilcoxon_exact
from saferl_guard.scheduler.controllers import AdaptiveEWMA, LinUCB, snap
from saferl_guard.scheduler.policies import RHO_GRID


# ---------------------------------------------------------------- stats
def test_wilcoxon_exact_known_values():
    assert wilcoxon_exact([1.0] * 10) == pytest.approx(2 / 1024)
    assert wilcoxon_exact([0.0] * 5) == 1.0
    # Symmetric differences: no evidence either way.
    assert wilcoxon_exact([1, -1, 2, -2, 3, -3]) == pytest.approx(1.0)
    # n=5, W+ = 15 (all positive) -> two-sided p = 2/32.
    assert wilcoxon_exact([0.5, 1.0, 1.5, 2.0, 2.5]) == pytest.approx(2 / 32)


def test_holm_and_bootstrap():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    lo, hi = bootstrap_ci([1.0] * 8)
    assert lo == hi == 1.0
    p = paired([2, 3, 4, 5, 6], [1, 2, 3, 4, 5])
    assert p["mean_diff"] == 1.0 and p["ci95"] == [1.0, 1.0] and p["n"] == 5


# ---------------------------------------------------------------- controllers
def test_snap_and_adaptive_ewma():
    assert snap(0.33) == 0.4 and snap(0.29) == 0.2 and snap(0.95) == 0.8
    c = AdaptiveEWMA(alpha=0.5)
    assert c.rho({"req_share_b": None}) == 0.4  # nothing seen yet: Paper 10 default
    assert c.rho({"req_share_b": 0.0}) == 0.0
    assert c.rho({"req_share_b": 1.0}) == 0.4  # ewma 0.5: equidistant, snap breaks ties to the lower point
    for _ in range(20):
        r = c.rho({"req_share_b": 1.0})
    assert r == 0.8  # clipped at 0.8


def test_linucb_learns_the_best_arm_and_freezes():
    rng = np.random.default_rng(0)
    bandit = LinUCB(alpha=0.5, seed=1)
    best = 3  # rho 0.6 pays most
    obs = {"req_share_b": 0.3, "req_rate_b_over_bg": 0.5, "req_rate_a_over_bg": 1.0, "queue_frac": 0.1,
           "coverage_b": 0.8, "bg_over_base": 1.0, "reward": None}
    for _ in range(400):
        rho = bandit.rho(obs)
        arm = RHO_GRID.index(rho)
        obs = {**obs, "reward": (1.0 if arm == best else 0.0) + 0.05 * rng.standard_normal()}
    frozen = bandit.frozen()
    assert all(frozen.rho(obs) == RHO_GRID[best] for _ in range(5))
    a0 = [A.copy() for A in frozen._A]
    frozen.rho({**obs, "reward": 99.0})
    assert all(np.array_equal(x, y) for x, y in zip(a0, frozen._A))  # frozen never updates


# ---------------------------------------------------------------- runner
def test_episode_metrics_and_invariants(small_pool, service, verdicts):
    w = R.workload_suite()[1]  # bursty
    pool = list(small_pool.values())
    reqs = R.make_requests(w, pool, 3, "test")
    for spec in [R.paper10_reference()] + R.queue_baselines(wf_share_b=0.4, best_rho=0.4, ewma_alpha=0.3,
                                                             linucb=LinUCB(alpha=0.5)):
        s = R.run_episode(spec, w, reqs, service, verdicts, seed=3)
        assert s["scheduler_bypass"] == 0 and s["shield_bypass"] == 0 and s["budget_ok"]
        assert s["n"] == len(reqs)
        assert s["fair_jain"] is None or 0.5 - 1e-9 <= s["fair_jain"] <= 1.0 + 1e-9
        assert s["overhead_sched_us"] > 0


def test_matched_traces_are_identical_across_policies(small_pool, service, verdicts):
    w = R.workload_suite()[0]
    pool = list(small_pool.values())
    assert R.make_requests(w, pool, 5, "val") == R.make_requests(w, pool, 5, "val")
    assert R.make_requests(w, pool, 5, "val") != R.make_requests(w, pool, 6, "val")
    a = R.run_episode(R.fixed_rho_spec(0.4), w, R.make_requests(w, pool, 5, "val"), service, verdicts, seed=5)
    b = R.run_episode(R.fixed_rho_spec(0.4), w, R.make_requests(w, pool, 5, "val"), service, verdicts, seed=5)
    for k in ("safe_slo_goodput", "sensitive_coverage", "uar", "n_strong"):
        assert a[k] == b[k]


def test_contraction_workload_halves_the_budget(small_pool, service, verdicts):
    ws = {w.name: w for w in R.workload_suite()}
    pool = list(small_pool.values())
    reqs = R.make_requests(ws["bursty"], pool, 1, "test")
    base = R.run_episode(R.fixed_rho_spec(0.4), ws["bursty"], reqs, service, verdicts, seed=1)
    cut = R.run_episode(R.fixed_rho_spec(0.4), ws["contraction"], reqs, service, verdicts, seed=1)
    assert cut["n_strong"] < base["n_strong"]

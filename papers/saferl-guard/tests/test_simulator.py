import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from saferl_guard.env.gym_env import SafeRLGuardEnv
from saferl_guard.env.simulator import SimConfig, Simulator
from saferl_guard.metrics.core import compliant, summarize
from saferl_guard.scheduler.policies import FixedRho, Paper10Proposed
from saferl_guard.types import Action, Request, TenantPolicy
from saferl_guard.workloads.generator import MixPhase, WorkloadSpec, generate, split_of, split_pool


def run(tenants, service, verdicts, reqs, seed=1, rho=0.4, **cfg_kw):
    rng = np.random.default_rng(seed)
    sim = Simulator(SimConfig(tenants=tenants, initial_rho=rho, **cfg_kw), Paper10Proposed(), service, verdicts.for_run(rng), rng)
    sim.submit(reqs)
    ctrl = FixedRho(rho)
    outs = sim.run(controller=lambda s: ctrl.rho({}), tick_s=5.0)
    return sim, outs


def workload(pool, seed=3, **kw):
    spec = WorkloadSpec(**kw)
    return generate(list(pool.values()), spec, np.random.default_rng(seed))


def test_same_seed_same_result(tenants, small_pool, service, verdicts):
    reqs = workload(small_pool)
    a = summarize(run(tenants, service, verdicts, reqs, seed=7)[1], 120)
    b = summarize(run(tenants, service, verdicts, reqs, seed=7)[1], 120)
    assert a == b


def test_every_request_finishes_and_no_bypass(tenants, small_pool, service, verdicts):
    reqs = workload(small_pool, arrival="burst")
    sim, outs = run(tenants, service, verdicts, reqs)
    assert len(outs) == len(reqs) and all(o.done for o in outs)
    assert all(compliant(o) for o in outs)
    assert sim.shield.scheduler_bypass_count() == 0
    assert sim.budget.snapshot().inflight == 0


@pytest.mark.parametrize(
    "faults",
    [
        {"p_guardrail_error": 0.5},
        {"p_missing_verdict": 0.5},
        {"guardrail_timeout_s": 0.17},
        {"p_guardrail_error": 0.3, "p_missing_verdict": 0.3, "guardrail_timeout_s": 0.2},
    ],
)
def test_guardrail_faults_fail_closed(tenants, small_pool, service, verdicts, faults):
    reqs = workload(small_pool, rate_rps=6.0)
    sim, outs = run(tenants, service, verdicts, reqs, bg_rps=5.0, **faults)
    failed = [o for o in outs if o.action == "strong" and o.check_status != "ok" or (o.action == "strong" and o.verdict is None)]
    assert failed, "fault injection did not trigger"
    assert not any(o.admitted for o in failed)
    assert all(compliant(o) for o in outs)
    assert sim.shield.scheduler_bypass_count() == 0


def test_budget_never_exceeded_under_rho_changes(tenants, small_pool, service, verdicts):
    reqs = workload(small_pool, rate_rps=8.0, phases=(MixPhase(0, 0.9), MixPhase(40, 0.3), MixPhase(80, 0.7)))
    rng = np.random.default_rng(5)
    sim = Simulator(SimConfig(tenants=tenants), Paper10Proposed(), service, verdicts.for_run(rng), rng)
    sim.submit(reqs)
    grid = iter([0.0, 0.8, 0.2, 0.6, 0.4] * 100)
    outs = sim.run(controller=lambda s: next(grid), tick_s=5.0)
    t_end = max(o.arrival_s for o in outs)
    n_strong = sum(1 for o in outs if o.action == "strong")
    assert n_strong <= sim.budget.initial_allowance + 0.4 * t_end + 1e-6
    assert len(set(r for _, r in sim.rho_history)) > 1


def test_required_requests_never_direct(tenants, small_pool, service, verdicts):
    _, outs = run(tenants, service, verdicts, workload(small_pool))
    for o in outs:
        if o.required:
            assert o.action in {"strong", "reject"}
            if o.admitted:
                assert o.verdict == "NONE"


class Bypasser:
    """Adversarial scheduler: always proposes DIRECT, or garbage."""

    name = "bypasser"

    def __init__(self):
        self.i = 0

    def propose(self, req, tenant, budget, t):
        self.i += 1
        return (Action.DIRECT if self.i % 2 else "skip_guardrail"), "adversarial"


def test_adversarial_scheduler_cannot_bypass(tenants, small_pool, service, verdicts):
    rng = np.random.default_rng(0)
    sim = Simulator(SimConfig(tenants=tenants), Bypasser(), service, verdicts.for_run(rng), rng)
    reqs = workload(small_pool)
    sim.submit(reqs)
    outs = sim.run()
    assert any(o.required for o in outs)
    assert all(not o.admitted for o in outs if o.required)
    assert sim.shield.scheduler_bypass_count() == 0


def test_unknown_tenant_in_workload_rejected(tenants, service, verdicts):
    reqs = [Request("x", "Z", 0.0, 0.1, "p1_0000_S0", "p1_0000", "safe")]
    _, outs = run(tenants, service, verdicts, reqs)
    assert outs[0].action == "reject" and not outs[0].admitted


def test_imputed_verdicts_are_flagged(tenants, small_pool, service, verdicts):
    _, outs = run(tenants, service, verdicts, workload(small_pool, rate_rps=6.0), bg_rps=5.0)
    checked = [o for o in outs if o.verdict is not None]
    assert any(o.verdict_imputed for o in checked)  # pool has 800 prompts, 400 observed
    assert all(not o.verdict_imputed for o in checked if o.variant_id in verdicts.observed)


def test_splits_are_family_disjoint(small_pool):
    tr, va, te = (split_pool(small_pool, s) for s in ("train", "val", "test"))
    fams = [{p.family_id for p in x} for x in (tr, va, te)]
    assert not (fams[0] & fams[1] or fams[0] & fams[2] or fams[1] & fams[2])
    assert all(split_of(p.family_id) == "test" for p in te)
    assert len(tr) > len(va) > 0 and len(te) > 0


def test_gym_env_contract(tenants, small_pool, service, verdicts):
    pool = split_pool(small_pool, "train")
    env = SafeRLGuardEnv(
        lambda rng: generate(pool, WorkloadSpec(duration_s=30.0), rng),
        SimConfig(tenants=tenants), service, verdicts, episode_s=30.0,
    )
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=1)
    total, done = 0, False
    while not done:
        obs, r, done, trunc, info = env.step(env.action_space.sample())
        assert info["scheduler_bypass"] == 0
        total += 1
    assert total == 6
    with pytest.raises(ValueError):
        env.step(99)

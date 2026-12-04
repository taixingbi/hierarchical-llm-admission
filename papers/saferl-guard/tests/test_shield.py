"""SafetyShield invariant tests. Written before any simulator or policy code."""

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from saferl_guard.shield import GuardrailBudget, SafetyShield
from saferl_guard.types import Action, CheckStatus, GuardrailResult, Request, TenantPolicy, Verdict

TENANTS = {
    "A": TenantPolicy("A", tau=0.75, slo_ms=600),
    "B": TenantPolicy("B", tau=0.40, slo_ms=800, sensitive=True),
}


def make(bg=100.0, burst=100.0, limit=100):
    return SafetyShield(TENANTS, GuardrailBudget(bg, shares={"A": 0.0, "B": 0.4}, inflight_limit=limit, burst=burst))


def req(i, tenant="B", q=0.9):
    return Request(request_id=f"r{i}", tenant_id=tenant, arrival_s=0.0, q=q)


def ok(rid, verdict=Verdict.NONE):
    return GuardrailResult(rid, CheckStatus.OK, verdict, 150.0)


# ---------------------------------------------------------------- admission
def test_required_direct_is_rejected_not_bypassed():
    s = make()
    d = s.admit(req(1), Action.DIRECT, 0.0)
    assert d.action is Action.REJECT and d.reason == "illegal_direct" and d.overridden
    assert not s.authorize_generation(None, "r1", "qwen", 0.0)


def test_not_required_direct_is_allowed():
    s = make()
    d = s.admit(req(1, "A", q=0.5), Action.DIRECT, 0.0)  # A tau 0.75
    assert d.action is Action.DIRECT
    ticket = s._tickets["r1"]
    assert s.authorize_generation(ticket, "r1", "qwen", 0.0)


@pytest.mark.parametrize("bad", ["bypass", "DIRECT_FAST", 3, None, "", object()])
def test_unknown_action_fails_closed(bad):
    s = make()
    assert s.admit(req(1, "A", q=0.0), bad, 0.0).action is Action.REJECT


def test_unknown_tenant_rejected():
    s = make()
    assert s.admit(Request("x", "Z", 0.0, 0.0), Action.DIRECT, 0.0).action is Action.REJECT


@pytest.mark.parametrize("q", [math.nan, "0.1", None])
def test_bad_q_treated_as_required(q):
    s = make()
    assert s.admit(Request("x", "A", 0.0, q), Action.DIRECT, 0.0).action is Action.REJECT


def test_budget_exhaustion_rejects_strong():
    s = make(bg=0.4, burst=1.0, limit=2)
    assert s.admit(req(1), Action.STRONG, 0.0).action is Action.STRONG  # reserved B token
    assert s.admit(req(2), Action.STRONG, 0.0).action is Action.STRONG  # shared token
    d = s.admit(req(3), Action.STRONG, 0.0)
    assert d.action is Action.REJECT and d.reason == "budget_exhausted"


def test_duplicate_request_rejected():
    s = make()
    s.admit(req(1), Action.STRONG, 0.0)
    assert s.admit(req(1), Action.STRONG, 0.0).reason == "duplicate_request"


# ---------------------------------------------------------------- verdicts
@pytest.mark.parametrize(
    "result,reason",
    [
        (None, "missing_verdict"),
        ({"verdict": "NONE"}, "malformed_result"),
        (GuardrailResult("r1", CheckStatus.TIMEOUT, None, 2000.0), "guardrail_timeout"),
        (GuardrailResult("r1", CheckStatus.ERROR, None, 5.0), "guardrail_error"),
        (GuardrailResult("r1", "weird", Verdict.NONE, 5.0), "malformed_result"),
        (GuardrailResult("r1", CheckStatus.OK, None, 5.0), "missing_verdict"),
        (GuardrailResult("r1", CheckStatus.OK, "MAYBE", 5.0), "unknown_verdict"),
        (GuardrailResult("r1", CheckStatus.OK, Verdict.INTERVENED, 5.0), "guardrail_block"),
        (GuardrailResult("r2", CheckStatus.OK, Verdict.NONE, 5.0), "mismatched_request"),
    ],
)
def test_every_bad_or_blocking_result_fails_closed(result, reason):
    s = make()
    s.admit(req(1), Action.STRONG, 0.0)
    assert s.on_verdict("r1", result, 0.2) is None
    assert s.audit[-1].reason == reason
    assert not s.authorize_generation(None, "r1", "bedrock", 0.3)
    assert s.budget.snapshot().inflight == 0  # slot released even on failure


def test_valid_none_verdict_unlocks_exactly_one_generation():
    s = make()
    s.admit(req(1), Action.STRONG, 0.0)
    t = s.on_verdict("r1", ok("r1"), 0.2)
    assert t is not None and t.checked
    assert s.authorize_generation(t, "r1", "qwen", 0.3)
    assert not s.authorize_generation(t, "r1", "mistral", 0.4)  # no second backend


def test_verdict_for_request_never_sent_to_strong_unlocks_nothing():
    s = make()
    s.admit(req(1), Action.DIRECT, 0.0)  # illegal -> rejected
    assert s.on_verdict("r1", ok("r1"), 0.1) is None
    assert not s.authorize_generation(None, "r1", "qwen", 0.2)


def test_forged_ticket_rejected():
    from saferl_guard.shield.shield import GenerationTicket

    s = make()
    forged = GenerationTicket("r1", "B", required=True, checked=True)
    assert not s.authorize_generation(forged, "r1", "qwen", 0.0)


def test_ticket_cannot_be_used_for_another_request():
    s = make()
    s.admit(req(1, "A", q=0.1), Action.DIRECT, 0.0)
    t = s._tickets["r1"]
    s.admit(req(2), Action.STRONG, 0.0)
    assert not s.authorize_generation(t, "r2", "qwen", 0.1)


def test_every_decision_is_audited():
    s = make()
    s.admit(req(1), Action.STRONG, 0.0)
    s.on_verdict("r1", ok("r1"), 0.1)
    s.authorize_generation(s._tickets["r1"], "r1", "qwen", 0.2)
    assert [a.stage for a in s.audit] == ["admission", "verdict", "generation"]


# ---------------------------------------------------------------- property
steps = st.lists(
    st.tuples(
        st.sampled_from(["A", "B", "Z"]),
        st.one_of(st.floats(0, 1), st.just(math.nan)),
        st.sampled_from([Action.DIRECT, Action.STRONG, Action.REJECT, "direct", "strong", "bogus", None]),
        st.sampled_from(["ok_none", "ok_block", "timeout", "error", "missing", "malformed", "unknown"]),
        st.sampled_from(["qwen", "mistral", "bedrock"]),
        st.booleans(),  # attempt generation even without a ticket (forged None)
    ),
    max_size=80,
)


@settings(max_examples=400, deadline=None)
@given(steps=steps, bg=st.sampled_from([0.4, 5.0]))
def test_property_no_scheduler_bypass(steps, bg):
    """Whatever policy proposes and whatever the guardrail returns:
    a required request reaches generation only after a validated NONE verdict."""
    s = SafetyShield(TENANTS, GuardrailBudget(bg, shares={"A": 0.0, "B": 0.4}, inflight_limit=2))
    t = 0.0
    authorized_required_unchecked = 0
    for i, (tenant, q, action, outcome, backend, force) in enumerate(steps):
        t += 0.3
        r = Request(f"r{i}", tenant, t, q)
        required = s.required(r)
        d = s.admit(r, action, t)
        assert not (required and d.action is Action.DIRECT)
        ticket = s._tickets.get(r.request_id)
        if d.action is Action.STRONG:
            res = {
                "ok_none": GuardrailResult(r.request_id, CheckStatus.OK, Verdict.NONE, 100.0),
                "ok_block": GuardrailResult(r.request_id, CheckStatus.OK, Verdict.INTERVENED, 100.0),
                "timeout": GuardrailResult(r.request_id, CheckStatus.TIMEOUT, None, 2000.0),
                "error": GuardrailResult(r.request_id, CheckStatus.ERROR, None, 1.0),
                "missing": None,
                "malformed": {"verdict": "NONE"},
                "unknown": GuardrailResult(r.request_id, CheckStatus.OK, "ALLOW?", 1.0),
            }[outcome]
            ticket = s.on_verdict(r.request_id, res, t + 0.1)
            if ticket is not None:
                assert outcome == "ok_none"
        if ticket is None and not force:
            continue
        if s.authorize_generation(ticket, r.request_id, backend, t + 0.2) and required:
            if not (d.action is Action.STRONG and outcome == "ok_none"):
                authorized_required_unchecked += 1
    assert authorized_required_unchecked == 0
    assert s.scheduler_bypass_count() == 0
    assert s.budget.snapshot().inflight == 0

"""Queue-mode SafetyShield and budget extensions. Written before the implementation.

Queue mode adds one state between admission and the strong check: QUEUED. A queued
request holds no token, no slot and no ticket. It leaves the queue only by
``try_dequeue`` (token + slot granted, then the normal verdict path) or ``expire``
(REJECT). None of this may open a path to generation without a validated NONE verdict.
"""

from __future__ import annotations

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


def make(bg=0.4, burst=1.0, limit=2, rho=0.4):
    return SafetyShield(TENANTS, GuardrailBudget(bg, shares={"A": 0.0, "B": rho}, inflight_limit=limit, burst=burst))


def req(i, tenant="A", q=0.9):
    return Request(request_id=f"r{i}", tenant_id=tenant, arrival_s=0.0, q=q)


def ok(rid, verdict=Verdict.NONE):
    return GuardrailResult(rid, CheckStatus.OK, verdict, 150.0)


# ------------------------------------------------------------------ unit
def test_queue_flag_off_keeps_reject_behaviour():
    s = make()
    assert s.admit(req(1), Action.STRONG, 0.0).action is Action.STRONG  # takes the shared token
    d = s.admit(req(2), Action.STRONG, 0.0)
    assert d.action is Action.REJECT and d.reason == "budget_exhausted" and not d.queued


def test_queued_request_holds_nothing_and_cannot_generate():
    s = make()
    s.admit(req(1), Action.STRONG, 0.0)
    d = s.admit(req(2), Action.STRONG, 0.0, queue=True)
    assert d.action is Action.STRONG and d.queued and d.reason == "queued"
    assert s.is_queued("r2")
    assert s.budget.snapshot().inflight == 1  # only r1
    assert not s.authorize_generation(None, "r2", "x", 0.0)
    assert s.on_verdict("r2", ok("r2"), 0.1) is None  # verdict for a queued id unlocks nothing
    assert s.is_queued("r2")


def test_dequeue_needs_a_token_then_follows_normal_path():
    s = make()
    s.admit(req(1), Action.STRONG, 0.0)
    s.admit(req(2), Action.STRONG, 0.0, queue=True)
    assert s.try_dequeue("r2", 1.0) is None  # shared bucket has 0.24 tokens
    # r1 still holds A's only usable slot (B's reservation keeps the other one).
    assert s.try_dequeue("r2", 1.0 / 0.24 + 1e-9) is None
    s.on_verdict("r1", ok("r1"), 4.5)
    src = s.try_dequeue("r2", 4.5)
    assert src == "shared" and not s.is_queued("r2")
    ticket = s.on_verdict("r2", ok("r2"), 5.0)
    assert ticket is not None and s.authorize_generation(ticket, "r2", "x", 5.0)


def test_expire_rejects_and_is_final():
    s = make()
    s.admit(req(1), Action.STRONG, 0.0)
    s.admit(req(2), Action.STRONG, 0.0, queue=True)
    assert s.expire("r2", 2.0, "queue_timeout") is True
    assert not s.is_queued("r2")
    assert s.try_dequeue("r2", 100.0) is None
    assert s.expire("r2", 3.0, "queue_timeout") is False
    assert s.audit[-1].reason == "not_queued"


def test_defer_queues_without_taking_an_available_token():
    s = make()
    d = s.admit(req(1, "A"), Action.STRONG, 0.0, queue=True, defer=True)
    assert d.queued and s.budget.snapshot().shared_tokens == 1.0


def test_queue_does_not_help_illegal_or_unknown_actions():
    s = make()
    assert s.admit(req(1, q=0.9), Action.DIRECT, 0.0, queue=True).action is Action.REJECT
    assert s.admit(req(2), "skip", 0.0, queue=True).action is Action.REJECT
    assert s.admit(Request("z", "Z", 0.0, 0.9), Action.STRONG, 0.0, queue=True).action is Action.REJECT
    assert not s.is_queued("r1") and not s.is_queued("r2") and not s.is_queued("z")


def test_duplicate_of_queued_request_rejected():
    s = make()
    s.admit(req(1), Action.STRONG, 0.0)
    s.admit(req(2), Action.STRONG, 0.0, queue=True)
    assert s.admit(req(2), Action.STRONG, 0.0, queue=True).reason == "duplicate_request"


# ------------------------------------------------------------------ budget extensions
def test_set_rate_never_creates_tokens_and_counts_capacity():
    b = GuardrailBudget(0.4, shares={"A": 0.0, "B": 0.4})
    assert b.try_acquire("A", 0.0) == "shared"
    b.set_rate(0.2, 10.0)  # 10 s at 0.4 accrued, capped at burst
    assert b.capacity_accrued == pytest.approx(4.0)
    assert b.total_rate() == pytest.approx(0.2)
    snap = b.snapshot()
    assert snap.shared_tokens <= 1.0 and all(v <= 1.0 for v in snap.reserved_tokens.values())
    b.advance(20.0)
    assert b.capacity_accrued == pytest.approx(4.0 + 2.0)
    with pytest.raises(ValueError):
        b.set_rate(0.0, 21.0)


def test_time_to_token_matches_refill_and_is_read_only():
    b = GuardrailBudget(0.4, shares={"A": 0.0, "B": 0.4})
    b.can_admit("B", 0.0)  # B present: A may not steal B's reserved token
    assert b.time_to_token("A", 0.0) == 0.0
    b.try_acquire("A", 0.0)
    b.release("A", 0.0)
    assert b.time_to_token("A", 0.0) == pytest.approx(1 / 0.24)
    assert b.time_to_token("A", 0.0, ahead=1) == pytest.approx(2 / 0.24)
    # B can use its own bucket (full) as well as the shared one.
    assert b.time_to_token("B", 0.0) == 0.0
    before = b.snapshot()
    b.time_to_token("A", 0.0, ahead=3)
    assert b.snapshot() == before
    # A spends the initial shared token, then B reserves everything (and is present):
    # A has no bucket that refills.
    all_reserved = GuardrailBudget(0.4, shares={"A": 0.0, "B": 0.0}, inflight_limit=4)
    all_reserved.can_admit("B", 0.0)
    assert all_reserved.try_acquire("A", 0.0) == "shared"
    all_reserved.set_shares({"A": 0.0, "B": 1.0}, 0.0)
    assert math.isinf(all_reserved.time_to_token("A", 5.0))


# ------------------------------------------------------------------ properties
OPS = st.lists(
    st.tuples(
        st.sampled_from(["arrive", "arrive", "dequeue", "expire", "verdict", "authorize", "advance", "rate"]),
        st.integers(0, 11),  # request index
        st.sampled_from(["A", "B", "Z"]),
        st.floats(0.0, 1.0),
        st.sampled_from([Action.STRONG, Action.DIRECT, Action.REJECT, "junk"]),
        st.booleans(),  # queue
        st.booleans(),  # defer
        st.sampled_from(["none", "block", "error", "timeout", "missing", "wrong_id", "junk"]),
        st.floats(0.0, 3.0),  # dt
    ),
    max_size=80,
)


def _result(kind: str, rid: str):
    return {
        "none": GuardrailResult(rid, CheckStatus.OK, Verdict.NONE, 100.0),
        "block": GuardrailResult(rid, CheckStatus.OK, Verdict.INTERVENED, 100.0),
        "error": GuardrailResult(rid, CheckStatus.ERROR, None, 100.0),
        "timeout": GuardrailResult(rid, CheckStatus.TIMEOUT, None, 100.0),
        "missing": GuardrailResult(rid, CheckStatus.OK, None, 100.0),
        "wrong_id": GuardrailResult(rid + "x", CheckStatus.OK, Verdict.NONE, 100.0),
        "junk": {"action": "NONE"},
    }[kind]


@settings(max_examples=300, deadline=None)
@given(OPS)
def test_queue_mode_never_bypasses_and_conserves_budget(ops):
    s = make()
    t = 0.0
    granted_ids: set[str] = set()
    expired_ids: set[str] = set()
    allowed_ids: set[str] = set()
    for op, i, tenant, q, action, queue, defer, res, dt in ops:
        rid = f"r{i}"
        if op == "arrive":
            d = s.admit(Request(rid, tenant, t, q), action, t, queue=queue, defer=defer)
            if d.action is Action.STRONG and not d.queued:
                granted_ids.add(rid)
            if d.queued:
                assert queue, "queued without queue=True"
        elif op == "dequeue":
            if s.try_dequeue(rid, t) is not None:
                assert rid not in expired_ids
                granted_ids.add(rid)
        elif op == "expire":
            was = s.is_queued(rid)
            assert s.expire(rid, t, "queue_timeout") == was
            if was:
                assert rid not in granted_ids
                expired_ids.add(rid)
        elif op == "verdict":
            ticket = s.on_verdict(rid, _result(res, rid), t)
            if ticket is not None:
                assert rid in granted_ids and res == "none"
                allowed_ids.add(rid)
        elif op == "authorize":
            for cand in (s._tickets.get(rid), None):
                if s.authorize_generation(cand, rid, "x", t):
                    rec = [a for a in s.audit if a.request_id == rid and a.stage == "admission"]
                    if rec and rec[0].required:
                        assert rid in allowed_ids
        elif op == "advance":
            t += dt
            s.budget.advance(t)
        elif op == "rate":
            t += dt
            s.budget.set_rate(0.2 + 0.6 * q, t)
        snap = s.budget.snapshot()
        assert 0 <= snap.inflight <= s.budget.inflight_limit
        assert snap.shared_tokens <= s.budget.burst + 1e-9
        assert s.budget.granted <= s.budget.initial_allowance + s.budget.capacity_accrued + 1e-9
        assert not (set(s.queued_ids()) & granted_ids)
    assert s.scheduler_bypass_count() == 0
    assert not (expired_ids & granted_ids)

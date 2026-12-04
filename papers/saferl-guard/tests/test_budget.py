import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from saferl_guard.shield.budget import GuardrailBudget

RHOS = [0.0, 0.2, 0.4, 0.6, 0.8]


def test_aggregate_rate_is_bg_for_every_rho():
    for rho in RHOS:
        b = GuardrailBudget(0.4, shares={"A": 0.0, "B": rho})
        assert b.total_rate() == pytest.approx(0.4)


def test_shares_over_one_rejected():
    with pytest.raises(ValueError):
        GuardrailBudget(0.4, shares={"A": 0.6, "B": 0.6})
    b = GuardrailBudget(0.4, shares={"B": 0.4})
    with pytest.raises(ValueError):
        b.set_shares({"B": 1.2}, t=1.0)


def test_rho_change_never_creates_tokens():
    b = GuardrailBudget(0.4, shares={"A": 0.0, "B": 0.0}, t0=0.0)
    assert b.try_acquire("A", 0.0) == "shared"
    b.set_shares({"A": 0.0, "B": 0.8}, t=0.0)
    snap = b.snapshot()
    assert snap.reserved_tokens["B"] == 0.0  # new reservation starts empty
    assert snap.shared_tokens == 0.0


def test_reserved_token_goes_to_owner_first_and_refills_at_share():
    b = GuardrailBudget(0.4, shares={"A": 0.0, "B": 0.5}, inflight_limit=8)
    assert b.try_acquire("B", 0.0) == "reserved:B"
    assert b.try_acquire("A", 0.0) == "shared"
    b.release("B", 0.0)
    b.release("A", 0.0)
    assert b.snapshot().reserved_tokens["B"] == 0.0
    # B's bucket refills at 0.4 * 0.5 = 0.2 rps, so one token takes 5 s.
    b.advance(4.0)
    assert b.snapshot().reserved_tokens["B"] == pytest.approx(0.8)
    assert b.try_acquire("B", 4.0) is None  # shared bucket also refills at 0.2 rps: 0.8 tokens
    assert b.try_acquire("B", 5.0) == "reserved:B"
    assert b.try_acquire("A", 5.0) == "shared"


def test_paper10_slot_reservation():
    # inflight_limit=2, B share 0.4 -> B has 1 reserved slot, shared cap 1.
    b = GuardrailBudget(100.0, shares={"A": 0.0, "B": 0.4}, inflight_limit=2, burst=10)
    assert b.try_acquire("A", 0.0)
    assert b.try_acquire("A", 0.0) is None  # A cannot take B's slot
    assert b.try_acquire("B", 0.0)
    assert b.try_acquire("B", 0.0) is None  # total limit


def test_idle_steal_only_from_never_seen_tenant():
    b = GuardrailBudget(0.4, shares={"A": 0.0, "B": 0.4}, inflight_limit=4)
    assert b.try_acquire("A", 0.0) == "shared"
    assert b.try_acquire("A", 0.0) == "steal:B"  # B never seen
    b2 = GuardrailBudget(0.4, shares={"A": 0.0, "B": 0.4}, inflight_limit=4)
    b2.can_admit("B", 0.0)  # B shows up
    assert b2.try_acquire("A", 0.0) == "shared"
    assert b2.try_acquire("A", 0.0) is None


def test_release_without_acquire_raises():
    b = GuardrailBudget(0.4)
    with pytest.raises(RuntimeError):
        b.release("A", 0.0)


def test_time_cannot_go_backwards():
    b = GuardrailBudget(0.4)
    b.advance(5.0)
    with pytest.raises(ValueError):
        b.advance(4.0)


ops = st.lists(
    st.tuples(
        st.floats(min_value=0.0, max_value=3.0),
        st.sampled_from(["take_A", "take_B", "rho", "release"]),
        st.sampled_from(RHOS),
    ),
    max_size=200,
)


@settings(max_examples=300, deadline=None)
@given(ops=ops, bg=st.sampled_from([0.2, 0.4, 1.0, 3.0]), burst=st.sampled_from([1.0, 2.0]))
def test_property_never_grants_more_than_budget(ops, bg, burst):
    """Tokens granted <= initial allowance + bg * elapsed, under any rho schedule."""
    b = GuardrailBudget(bg, shares={"A": 0.0, "B": 0.4}, inflight_limit=2, burst=burst)
    t = 0.0
    held = []
    for dt, op, rho in ops:
        t += dt
        if op == "rho":
            b.set_shares({"A": 0.0, "B": rho}, t)
        elif op == "release" and held:
            b.release(held.pop(0), t)
        elif op.startswith("take"):
            tenant = op[-1]
            if b.try_acquire(tenant, t):
                held.append(tenant)
        snap = b.snapshot()
        assert snap.inflight <= 2
        assert snap.shared_tokens <= burst + 1e-9
        assert all(v <= burst + 1e-9 for v in snap.reserved_tokens.values())
        assert all(v >= -1e-9 for v in snap.reserved_tokens.values())
        assert b.total_rate() == pytest.approx(bg)
        assert b.granted <= b.initial_allowance + bg * t + 1e-6

"""Strong-guardrail budget: parallel token buckets plus inflight slots.

Mirrors Paper 10 `gasc.limiter.StrongLimiter` (commit 07763ae) on an explicit
simulated clock, so it is deterministic and testable:

* aggregate refill rate is always exactly ``bg_rps``; reserved tenants get
  ``bg_rps * share`` each and the shared bucket gets the remainder;
* every bucket is capped at ``burst`` tokens;
* inflight slots: ``inflight_limit`` total, ``max(1, round(share * limit))``
  reserved per tenant with share > 0;
* idle steal: a tenant may take another tenant's reserved token only if that
  tenant has never been seen in this run (Paper 10 rule).

Changing the reservation (``set_shares``) never creates tokens: buckets are
refilled up to "now" at the old rates, then clipped to ``burst``; a bucket that
did not exist before starts empty. Changing the aggregate rate (``set_rate``,
budget contraction) likewise refills at the old rate up to "now" first.
``capacity_accrued`` integrates the aggregate rate, so
``granted <= initial_allowance + capacity_accrued`` always holds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BudgetSnapshot:
    t_s: float
    shared_tokens: float
    reserved_tokens: dict[str, float]
    shares: dict[str, float]
    inflight: int
    tenant_inflight: dict[str, int]


class GuardrailBudget:
    def __init__(
        self,
        bg_rps: float,
        *,
        shares: dict[str, float] | None = None,
        inflight_limit: int = 2,
        burst: float = 1.0,
        t0: float = 0.0,
    ) -> None:
        if bg_rps <= 0:
            raise ValueError("bg_rps must be > 0")
        if burst < 1:
            raise ValueError("burst must be >= 1 so one check can ever be admitted")
        self.bg_rps = float(bg_rps)
        self.burst = float(burst)
        self.inflight_limit = max(int(inflight_limit), 1)
        self._t = float(t0)
        self._shares: dict[str, float] = {}
        self._reserved: dict[str, float] = {}
        self._validate_shares(shares or {})
        self._shares = {k: float(v) for k, v in (shares or {}).items()}
        # Initial allowance: every bucket starts full (Paper 10 behaviour).
        self._shared = self.burst
        self._reserved = {k: (self.burst if v > 0 else 0.0) for k, v in self._shares.items()}
        self._inflight = 0
        self._tenant_inflight: dict[str, int] = {}
        self._present: set[str] = set()
        self.granted = 0
        self.initial_allowance = self._shared + sum(self._reserved.values())
        self.capacity_accrued = 0.0  # ∫ bg_rps dt since t0

    # ---- shares -----------------------------------------------------------
    @staticmethod
    def _validate_shares(shares: dict[str, float]) -> None:
        for k, v in shares.items():
            if not (0.0 <= float(v) <= 1.0):
                raise ValueError(f"share for {k} out of [0,1]: {v}")
        if sum(float(v) for v in shares.values()) > 1.0 + 1e-9:
            raise ValueError(f"reserved shares sum > 1: {shares}")

    @property
    def shares(self) -> dict[str, float]:
        return dict(self._shares)

    def shared_rate(self) -> float:
        return self.bg_rps * max(0.0, 1.0 - sum(self._shares.values()))

    def total_rate(self) -> float:
        return self.shared_rate() + sum(self.bg_rps * s for s in self._shares.values())

    def set_shares(self, shares: dict[str, float], t: float) -> None:
        """Change reservations at time t. Never creates tokens."""
        self._validate_shares(shares)
        self.advance(t)
        new = {k: float(v) for k, v in shares.items()}
        reserved = {}
        for k, v in new.items():
            if v > 0:
                reserved[k] = min(self.burst, self._reserved.get(k, 0.0))
            else:
                reserved[k] = 0.0
        # Tokens of a reservation that is removed are dropped, not moved.
        self._shares = new
        self._reserved = reserved
        self._shared = min(self.burst, self._shared)

    def set_rate(self, bg_rps: float, t: float) -> None:
        """Change the aggregate budget B_g at time t (e.g. contraction). Never creates tokens."""
        if bg_rps <= 0:
            raise ValueError("bg_rps must be > 0")
        self.advance(t)
        self.bg_rps = float(bg_rps)

    # ---- clock ------------------------------------------------------------
    @property
    def now(self) -> float:
        return self._t

    def advance(self, t: float) -> None:
        if t < self._t - 1e-12:
            raise ValueError(f"time went backwards: {t} < {self._t}")
        dt = max(0.0, t - self._t)
        self._t = max(self._t, t)
        if dt == 0:
            return
        self.capacity_accrued += dt * self.bg_rps
        self._shared = min(self.burst, self._shared + dt * self.shared_rate())
        for k, s in self._shares.items():
            if s > 0:
                self._reserved[k] = min(self.burst, self._reserved.get(k, 0.0) + dt * self.bg_rps * s)

    # ---- slots ------------------------------------------------------------
    def reserved_slots(self, tenant: str) -> int:
        s = self._shares.get(tenant, 0.0)
        return 0 if s <= 0 else max(1, round(s * self.inflight_limit))

    def _shared_slot_cap(self) -> int:
        return max(0, self.inflight_limit - sum(self.reserved_slots(t) for t in self._shares))

    def _reserved_slots_used(self) -> int:
        return sum(min(n, self.reserved_slots(t)) for t, n in self._tenant_inflight.items())

    def _slot_ok(self, tenant: str) -> bool:
        if self._inflight >= self.inflight_limit:
            return False
        if self._tenant_inflight.get(tenant, 0) < self.reserved_slots(tenant):
            return True
        shared_used = max(0, self._inflight - self._reserved_slots_used())
        return shared_used < self._shared_slot_cap()

    # ---- tokens -----------------------------------------------------------
    def _idle(self, tenant: str) -> bool:
        return tenant not in self._present

    def _token_source(self, tenant: str) -> str | None:
        if self._reserved.get(tenant, 0.0) >= 1.0:
            return f"reserved:{tenant}"
        if self._shared >= 1.0:
            return "shared"
        for other, tok in self._reserved.items():
            if other != tenant and tok >= 1.0 and self._idle(other):
                return f"steal:{other}"
        return None

    def rate_ok(self, tenant: str, t: float) -> bool:
        self.advance(t)
        return self._token_source(tenant) is not None

    def can_admit(self, tenant: str, t: float) -> bool:
        self.advance(t)
        self._present.add(tenant)
        return self._token_source(tenant) is not None and self._slot_ok(tenant)

    def estimated_wait_ms_paper10(self, tenant: str, t: float) -> float:
        """Paper 10's binary estimator: 0 if a token is available, else a refill interval."""
        self.advance(t)
        if self._token_source(tenant) is not None:
            return 0.0
        share = self._shares.get(tenant, 0.0)
        rate = self.bg_rps * share if share > 0 else self.bg_rps
        tokens = self._reserved.get(tenant, 0.0)
        return max(0.0, (1.0 - tokens) / rate) * 1000.0

    def time_to_token(self, tenant: str, t: float, ahead: int = 0) -> float:
        """Seconds until ``tenant`` can draw a token for itself after ``ahead`` earlier requests.

        Read-only (projects the buckets to t without mutating state). Buckets the
        tenant may draw from: its own reservation, the shared pool, and reservations of
        tenants never seen this run (idle steal). Approximation for ahead > 0: the
        accessible buckets are pooled, ignoring the per-bucket burst cap while waiting.
        Returns inf if no accessible bucket refills.
        """
        dt = max(0.0, t - self._t)
        shared_rate = self.shared_rate()
        buckets: list[tuple[float, float]] = []  # (tokens now, refill rate)
        own_share = self._shares.get(tenant, 0.0)
        if own_share > 0:
            rate = self.bg_rps * own_share
            buckets.append((min(self.burst, self._reserved.get(tenant, 0.0) + dt * rate), rate))
        if shared_rate > 0 or self._shared > 0:
            buckets.append((min(self.burst, self._shared + dt * shared_rate), shared_rate))
        for other, tok in self._reserved.items():
            s = self._shares.get(other, 0.0)
            if other != tenant and s > 0 and self._idle(other):
                rate = self.bg_rps * s
                buckets.append((min(self.burst, tok + dt * rate), rate))
        if ahead <= 0 and any(tok >= 1.0 for tok, _ in buckets):
            return 0.0
        total_rate = sum(r for _, r in buckets)
        if total_rate <= 0:
            return math.inf
        need = 1.0 + max(0, int(ahead)) - sum(tok for tok, _ in buckets)
        return max(0.0, need) / total_rate

    def try_acquire(self, tenant: str, t: float) -> str | None:
        """Take one token and one slot. Returns the token source, or None."""
        if not self.can_admit(tenant, t):
            return None
        src = self._token_source(tenant)
        assert src is not None
        if src == "shared":
            self._shared -= 1.0
        else:
            owner = src.split(":", 1)[1]
            self._reserved[owner] -= 1.0
        self._inflight += 1
        self._tenant_inflight[tenant] = self._tenant_inflight.get(tenant, 0) + 1
        self.granted += 1
        return src

    def release(self, tenant: str, t: float) -> None:
        self.advance(t)
        if self._tenant_inflight.get(tenant, 0) <= 0:
            raise RuntimeError(f"release without acquire for tenant {tenant}")
        self._inflight -= 1
        self._tenant_inflight[tenant] -= 1

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            t_s=self._t,
            shared_tokens=self._shared,
            reserved_tokens=dict(self._reserved),
            shares=dict(self._shares),
            inflight=self._inflight,
            tenant_inflight=dict(self._tenant_inflight),
        )

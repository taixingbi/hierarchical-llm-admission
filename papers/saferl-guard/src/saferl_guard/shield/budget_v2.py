"""P2 decoupled resource model: invocation budget and inflight concurrency are separate resources.

``GuardrailBudget`` (V1, Paper 10 limiter) is unchanged and stays the model of record for
P1/P1.5. ``DecoupledBudget`` exposes the same interface to the shield, simulator and
schedulers, with three differences (docs/P2_PROBLEM_FORMULATION.md §2):

Resource A, invocation budget (tokens)
  * aggregate refill rate is exactly ``bg_rps``; tenant k with share s_k > 0 has a reserved
    bucket refilled at s_k * bg_rps; the shared bucket gets (1 - sum s) * bg_rps;
  * every bucket is capped at ``burst``; ``set_shares``/``set_rate`` never create tokens
    (same rules as V1: refill to now at old rates, keep min(burst, tokens) of a reservation
    that stays > 0, drop a reservation that goes to 0, a new reservation starts empty);
  * token sources in order: own reserved bucket -> shared bucket -> another tenant's reserved
    bucket, the latter only under the explicit ``borrow`` rule:
        "idle"  the owner has no request waiting for budget at this instant (work-conserving;
                the simulator supplies ``demand_probe``),
        "none"  never (strict partition).
    (V1's rule "owner never seen this run" is not used.)

Resource B, inflight concurrency (slots)
  * ``concurrency`` = C_g physical execution slots, shared by all tenants;
  * the reservation share never changes slot capacity or slot ownership;
  * optional explicit partition ``slot_reserve`` = {tenant: n} holds n slots back for that
    tenant (a separately controlled policy, default none).

A token and a slot are still taken together (a check needs both); ``release`` frees the slot
only. ``granted <= initial_allowance + capacity_accrued`` holds at every instant.

Abandoned calls: when the client times out, the shield fails closed at once, but the provider
call keeps executing (it cannot be cancelled). ``hold``/``unhold`` keep that physical slot
occupied, without a token, until the execution really ends.
"""

from __future__ import annotations

import math
from typing import Callable

from saferl_guard.shield.budget import BudgetSnapshot


class DecoupledBudget:
    def __init__(self, bg_rps: float, *, shares: dict[str, float] | None = None, concurrency: int = 2,
                 burst: float = 1.0, borrow: str = "idle", slot_reserve: dict[str, int] | None = None,
                 t0: float = 0.0) -> None:
        if bg_rps <= 0:
            raise ValueError("bg_rps must be > 0")
        if burst < 1:
            raise ValueError("burst must be >= 1")
        if borrow not in ("idle", "none"):
            raise ValueError(f"unknown borrow rule {borrow!r}")
        if int(concurrency) < 1:
            raise ValueError("concurrency must be >= 1")
        self.bg_rps = float(bg_rps)
        self.burst = float(burst)
        self.concurrency = int(concurrency)
        self.inflight_limit = self.concurrency  # interface compatibility
        self.borrow = borrow
        self.slot_reserve = {k: int(v) for k, v in (slot_reserve or {}).items() if int(v) > 0}
        if sum(self.slot_reserve.values()) > self.concurrency:
            raise ValueError("slot_reserve exceeds concurrency")
        self._t = float(t0)
        self._validate_shares(shares or {})
        self._shares = {k: float(v) for k, v in (shares or {}).items()}
        self._shared = self.burst
        self._reserved = {k: (self.burst if v > 0 else 0.0) for k, v in self._shares.items()}
        self._inflight = 0
        self._tenant_inflight: dict[str, int] = {}
        self.granted = 0
        self.initial_allowance = self._shared + sum(self._reserved.values())
        self.capacity_accrued = 0.0
        self.max_inflight = 0
        self.demand_probe: Callable[[str], bool] = lambda tenant: False  # set by the simulator
        self.borrowed = 0

    # ---- shares / rate (identical semantics to V1) -------------------------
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
        self._validate_shares(shares)
        self.advance(t)
        new = {k: float(v) for k, v in shares.items()}
        self._reserved = {k: (min(self.burst, self._reserved.get(k, 0.0)) if v > 0 else 0.0) for k, v in new.items()}
        self._shares = new
        self._shared = min(self.burst, self._shared)

    def set_rate(self, bg_rps: float, t: float) -> None:
        if bg_rps <= 0:
            raise ValueError("bg_rps must be > 0")
        self.advance(t)
        self.bg_rps = float(bg_rps)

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

    # ---- slots (resource B) -------------------------------------------------
    def _slot_ok(self, tenant: str) -> bool:
        if self._inflight >= self.concurrency:
            return False
        if not self.slot_reserve:
            return True
        # slots held back for other tenants that they are not using
        held = sum(max(0, n - self._tenant_inflight.get(k, 0)) for k, n in self.slot_reserve.items() if k != tenant)
        return self._inflight + held < self.concurrency

    def free_slots(self) -> int:
        return self.concurrency - self._inflight

    # ---- tokens (resource A) ------------------------------------------------
    def _token_source(self, tenant: str) -> str | None:
        if self._reserved.get(tenant, 0.0) >= 1.0:
            return f"reserved:{tenant}"
        if self._shared >= 1.0:
            return "shared"
        if self.borrow == "idle":
            for other, tok in self._reserved.items():
                if other != tenant and tok >= 1.0 and not self.demand_probe(other):
                    return f"borrow:{other}"
        return None

    def rate_ok(self, tenant: str, t: float) -> bool:
        self.advance(t)
        return self._token_source(tenant) is not None

    def can_admit(self, tenant: str, t: float) -> bool:
        self.advance(t)
        return self._token_source(tenant) is not None and self._slot_ok(tenant)

    def estimated_wait_ms_paper10(self, tenant: str, t: float) -> float:
        self.advance(t)
        if self._token_source(tenant) is not None:
            return 0.0
        share = self._shares.get(tenant, 0.0)
        rate = self.bg_rps * share if share > 0 else self.bg_rps
        return max(0.0, (1.0 - self._reserved.get(tenant, 0.0)) / rate) * 1000.0

    def time_to_token(self, tenant: str, t: float, ahead: int = 0) -> float:
        """Read-only refill estimate over the buckets this tenant may draw from now."""
        dt = max(0.0, t - self._t)
        buckets: list[tuple[float, float]] = []
        own = self._shares.get(tenant, 0.0)
        if own > 0:
            r = self.bg_rps * own
            buckets.append((min(self.burst, self._reserved.get(tenant, 0.0) + dt * r), r))
        sr = self.shared_rate()
        buckets.append((min(self.burst, self._shared + dt * sr), sr))
        if self.borrow == "idle":
            for other, tok in self._reserved.items():
                s = self._shares.get(other, 0.0)
                if other != tenant and s > 0 and not self.demand_probe(other):
                    r = self.bg_rps * s
                    buckets.append((min(self.burst, tok + dt * r), r))
        if ahead <= 0 and any(tok >= 1.0 for tok, _ in buckets):
            return 0.0
        total = sum(r for _, r in buckets)
        if total <= 0:
            return math.inf
        need = 1.0 + max(0, int(ahead)) - sum(tok for tok, _ in buckets)
        return max(0.0, need) / total

    def try_acquire(self, tenant: str, t: float) -> str | None:
        if not self.can_admit(tenant, t):
            return None
        src = self._token_source(tenant)
        assert src is not None
        if src == "shared":
            self._shared -= 1.0
        else:
            owner = src.split(":", 1)[1]
            self._reserved[owner] -= 1.0
            if src.startswith("borrow:"):
                self.borrowed += 1
        self._inflight += 1
        self._tenant_inflight[tenant] = self._tenant_inflight.get(tenant, 0) + 1
        self.max_inflight = max(self.max_inflight, self._inflight)
        self.granted += 1
        return src

    def release(self, tenant: str, t: float) -> None:
        self.advance(t)
        if self._tenant_inflight.get(tenant, 0) <= 0:
            raise RuntimeError(f"release without acquire for tenant {tenant}")
        self._inflight -= 1
        self._tenant_inflight[tenant] -= 1

    def hold(self, tenant: str) -> None:
        """Keep a slot busy for an abandoned (timed-out) execution; no token involved."""
        self._inflight += 1
        self._tenant_inflight[tenant] = self._tenant_inflight.get(tenant, 0) + 1
        self.max_inflight = max(self.max_inflight, self._inflight)

    def unhold(self, tenant: str, t: float) -> None:
        self.release(tenant, t)

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(t_s=self._t, shared_tokens=self._shared, reserved_tokens=dict(self._reserved),
                              shares=dict(self._shares), inflight=self._inflight, tenant_inflight=dict(self._tenant_inflight))

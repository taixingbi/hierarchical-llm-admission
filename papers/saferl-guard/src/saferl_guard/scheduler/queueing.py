"""Queue disciplines and queue-aware per-request schedulers (P1 queue mode).

A discipline only orders the requests waiting for strong-guardrail budget. The
SafetyShield still decides whether budget exists (``try_dequeue``), so no
discipline can create budget or skip a check.

Disciplines
  paper10_poll   Paper 10 ``StrongLimiter`` queue: every waiter polls on its own
                 50 ms timer and all waiters retry when a slot is released. A
                 newcomer that finds budget takes it at once (no FIFO guarantee).
                 Used to calibrate against Paper 10's queue-mode cells.
  fifo           One queue in arrival order; only the head may take budget.
  fifo_wc        Arrival order, work-conserving: a request that cannot use the
                 available token (e.g. another tenant's reservation) does not
                 block the requests behind it. Used with reservation controllers.
  priority       Strict priority by tenant order (sensitive first). Lower tiers
                 wait while any higher-tier request is queued.
  weighted_fair  Per-tenant FIFO queues served by weighted fair queueing (lowest
                 served/weight first). Work-conserving: if the chosen tenant
                 cannot use the available token, the next tenant may.
  edf            Earliest absolute safety-stage deadline first (arrival + tenant
                 slo), work-conserving. Added in P1.5 (W4); a newcomer waits only
                 behind requests whose deadline is not later than its own.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal, Protocol

from saferl_guard.shield.budget import GuardrailBudget
from saferl_guard.types import Action, Request, TenantPolicy

Discipline = Literal["paper10_poll", "fifo", "fifo_wc", "priority", "weighted_fair", "edf"]
DISCIPLINES: tuple[str, ...] = ("paper10_poll", "fifo", "fifo_wc", "priority", "weighted_fair", "edf")


@dataclass
class QueueState:
    """Waiting requests in arrival order plus the discipline's bookkeeping."""

    discipline: Discipline = "fifo"
    priority_order: tuple[str, ...] = ("B", "A")
    weights: dict[str, float] = field(default_factory=lambda: {"A": 1.0, "B": 1.0})
    waiting: "OrderedDict[str, Request]" = field(default_factory=OrderedDict)
    served: dict[str, int] = field(default_factory=dict)
    deadlines_s: dict[str, float] = field(default_factory=dict)  # tenant -> relative deadline (edf)

    def __post_init__(self) -> None:
        if self.discipline not in DISCIPLINES:
            raise ValueError(f"unknown queue discipline {self.discipline!r}")

    def __len__(self) -> int:
        return len(self.waiting)

    def add(self, req: Request) -> None:
        self.waiting[req.request_id] = req

    def remove(self, rid: str) -> None:
        self.waiting.pop(rid, None)

    def mark_served(self, tenant: str) -> None:
        self.served[tenant] = self.served.get(tenant, 0) + 1

    def _rank(self, tenant: str) -> int:
        try:
            return self.priority_order.index(tenant)
        except ValueError:
            return len(self.priority_order)

    def _wfq_key(self, tenant: str) -> tuple[float, int]:
        w = max(1e-9, float(self.weights.get(tenant, 1.0)))
        return (self.served.get(tenant, 0) / w, self._rank(tenant))

    def deadline(self, req: Request) -> float:
        return req.arrival_s + float(self.deadlines_s.get(req.tenant_id, 0.0))

    def must_wait_behind_queue(self, req: Request) -> bool:
        """Should a newcomer join the queue instead of trying budget first?"""
        if self.discipline == "paper10_poll" or not self.waiting:
            return False
        if self.discipline == "edf":
            mine = self.deadline(req)
            return any(self.deadline(r) <= mine for r in self.waiting.values())
        if self.discipline == "priority":
            mine = self._rank(req.tenant_id)
            return any(self._rank(r.tenant_id) <= mine for r in self.waiting.values())
        return True  # fifo, weighted_fair: never jump waiting requests

    def candidates(self) -> tuple[list[str], bool]:
        """(request ids to try in order, stop_at_first_failure)."""
        reqs = list(self.waiting.values())
        if self.discipline in ("fifo", "fifo_wc", "paper10_poll"):
            return [r.request_id for r in reqs], self.discipline == "fifo"
        if self.discipline == "priority":
            reqs.sort(key=lambda r: self._rank(r.tenant_id))  # stable: FIFO within a tier
            return [r.request_id for r in reqs], True
        if self.discipline == "edf":
            reqs.sort(key=self.deadline)  # stable: arrival order among equal deadlines
            return [r.request_id for r in reqs], False
        heads: dict[str, Request] = {}
        for r in reqs:
            heads.setdefault(r.tenant_id, r)
        order = sorted(heads, key=self._wfq_key)
        return [heads[t].request_id for t in order], False

    def ahead(self, tenant: str) -> int:
        """Requests the discipline will serve before a newcomer of ``tenant`` (estimate)."""
        if self.discipline in ("fifo", "paper10_poll"):
            return len(self.waiting)
        if self.discipline in ("fifo_wc", "edf"):
            # Others' queued requests compete only for buckets this tenant can also use;
            # approximate with all of them (conservative).
            return len(self.waiting)
        own = sum(1 for r in self.waiting.values() if r.tenant_id == tenant)
        if self.discipline == "priority":
            mine = self._rank(tenant)
            return sum(1 for r in self.waiting.values() if self._rank(r.tenant_id) <= mine)
        # weighted_fair, two-class approximation: interleave with the other tenants'
        # queues in proportion to the weights.
        w_own = max(1e-9, float(self.weights.get(tenant, 1.0)))
        others = 0.0
        for t in {r.tenant_id for r in self.waiting.values()} - {tenant}:
            n_t = sum(1 for r in self.waiting.values() if r.tenant_id == t)
            others += min(n_t, (own + 1) * float(self.weights.get(t, 1.0)) / w_own)
        return own + int(round(others))


class QueueView(Protocol):
    def ahead(self, tenant: str) -> int: ...

    def server_backlog_s(self, t: float) -> float: ...


# ----------------------------------------------------------------- schedulers
@dataclass
class Paper10Policy:
    """Replica of Paper 10 ``gasc.scheduler.decide`` + ``replay_exec.decide_for`` (07763ae).

    Covers always_strong / risk_only / load_aware / proposed and the E6 switches.
    Binary wait estimator; ``available`` forced True for always_strong / load_aware.
    ``need_strong`` follows the *policy's* threshold (tenant tau for proposed with
    use_tenant, else the global tau), exactly as Paper 10.
    """

    policy: str = "proposed"
    use_tenant: bool | None = None
    use_deadline: bool = True
    use_early_reject: bool = True
    global_tau: float = 0.5
    t_strong_ms: float = 215.0
    t_llm_ms: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        if self.policy not in ("always_strong", "risk_only", "load_aware", "proposed"):
            raise ValueError(f"unknown Paper 10 policy {self.policy!r}")
        if self.use_tenant is None:
            self.use_tenant = self.policy == "proposed"
        self.name = self.name or f"paper10_{self.policy}"

    def tau(self, tenant: TenantPolicy) -> float:
        return tenant.tau if (self.policy == "proposed" and self.use_tenant) else self.global_tau

    def propose(self, req: Request, tenant: TenantPolicy, budget: GuardrailBudget, t: float, queue: QueueView | None = None) -> tuple[Action, str]:
        available = budget.can_admit(req.tenant_id, t)  # marks tenant present, as Paper 10
        if self.policy in ("always_strong", "load_aware"):
            available = True
        need = True if self.policy == "always_strong" else req.q >= self.tau(tenant)
        if not need:
            return Action.DIRECT, "below_threshold"
        if self.policy == "risk_only":
            return Action.STRONG, "risk_only"
        if self.use_deadline and self.use_early_reject:
            est = budget.estimated_wait_ms_paper10(req.tenant_id, t)
            if est + self.t_strong_ms + self.t_llm_ms > tenant.slo_ms:
                return Action.REJECT, "deadline"
        if available:
            return Action.STRONG, "strong_available"
        if self.policy == "load_aware" or not self.use_early_reject:
            return Action.STRONG, "queue_anyway"
        return Action.REJECT, "safety_floor"


@dataclass
class DeadlineQueueScheduler:
    """Baseline per-request scheduler for queue mode.

    Required (q ≥ tenant tau) requests go STRONG and may queue, unless the estimated
    wait + service would miss the tenant deadline (REJECT "deadline"). Not-required
    requests go DIRECT.

    estimator
      refill   tokens: time for the tenant's buckets to cover this request after the
               ``ahead`` requests the discipline serves first; plus the serialised
               guardrail backlog.
      paper10  Paper 10's binary estimator (0 or one full refill interval).
    """

    estimator: Literal["refill", "paper10"] = "refill"
    t_strong_ms: float = 215.0
    t_llm_ms: float = 0.0
    name: str = "deadline_queue"

    def estimate_wait_ms(self, req: Request, budget: GuardrailBudget, t: float, queue: QueueView | None) -> float:
        if self.estimator == "paper10":
            return budget.estimated_wait_ms_paper10(req.tenant_id, t)
        ahead = queue.ahead(req.tenant_id) if queue is not None else 0
        tok_s = budget.time_to_token(req.tenant_id, t, ahead=ahead)
        backlog_s = queue.server_backlog_s(t) if queue is not None else 0.0
        return (max(tok_s, backlog_s)) * 1000.0

    def propose(self, req: Request, tenant: TenantPolicy, budget: GuardrailBudget, t: float, queue: QueueView | None = None) -> tuple[Action, str]:
        budget.can_admit(req.tenant_id, t)  # mark present (idle-steal semantics)
        if not tenant.requires_strong(req.q):
            return Action.DIRECT, "below_threshold"
        est = self.estimate_wait_ms(req, budget, t, queue)
        if est + self.t_strong_ms + self.t_llm_ms > tenant.slo_ms:
            return Action.REJECT, "deadline"
        return Action.STRONG, "strong_queue"

"""Discrete-event simulator of the safety stage (P1).

Models Paper 10's E2 setting: one gateway, parallel token buckets (Bg), two
inflight slots, ApplyGuardrail calls serialised behind one lock, LLM not called
(safety-stage latency only). Every admission, verdict and generation goes
through the SafetyShield.

Queue mode (``SimConfig.queue``): a STRONG request without budget waits in the
shield's queue (``SafetyShield.admit(queue=True)``) until a discipline gets it
budget or its queue deadline passes (REJECT ``queue_timeout``). Off by default,
so the reject-mode path is unchanged and reproduces P1-G1.

Common random numbers (``SimConfig.crn_seed``): service time and fault draws are
keyed by request id, so two policies run on the same trace see the same service
time for the same request. Off by default (the calibration uses the rng stream).

Provider-side schedules (P1.5, opt-in): ``service_scale_schedule`` multiplies the
drawn guardrail service time from a given time on (provider latency change), and
``fault_schedule`` overrides the error / missing-verdict probabilities from a given
time on (provider faults). Both are deterministic step schedules; both default to
empty, which leaves every earlier result unchanged. Gateway-side budget changes stay
in ``rate_schedule``.

Budget invariant monitor (P1.5): after every grant the simulator checks the
time-varying cumulative invariant granted(t) <= initial_allowance + integral_0^t B_g(s) ds
and counts violations (``budget_violations``; must stay 0).

P2 decoupled resources (opt-in, ``resource_model="decoupled"``): the budget is a
``DecoupledBudget`` (tokens and C_g shared execution slots are separate; rho never
changes slots; explicit idle-borrow rule). ``serialize_guardrail`` should then be False
so that C_g checks really execute concurrently. Default ``"paper10"`` is unchanged.

Outputs are simulator estimates, never observations (see docs/PROTOCOL.md).
"""

from __future__ import annotations

import heapq
import inspect
import itertools
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np

from saferl_guard.env.models import RunVerdicts, ServiceModel, keyed_uniform
from saferl_guard.scheduler.policies import RequestScheduler
from saferl_guard.scheduler.queueing import Discipline, QueueState
from saferl_guard.shield import GuardrailBudget, SafetyShield
from saferl_guard.shield.budget_v2 import DecoupledBudget
from saferl_guard.types import Action, CheckStatus, GuardrailResult, Request, TenantPolicy, Verdict


@dataclass
class SimConfig:
    tenants: dict[str, TenantPolicy]
    bg_rps: float = 0.4
    inflight_limit: int = 2
    burst: float = 1.0
    sensitive_tenant: str = "B"
    initial_rho: float = 0.4
    serialize_guardrail: bool = True  # Paper 10 api_lock
    guardrail_timeout_s: float | None = None  # None = wait for the verdict (Paper 10)
    p_guardrail_error: float = 0.0  # fault injection: API exception
    p_missing_verdict: float = 0.0  # fault injection: response without action
    backend: str = "none"  # P1: safety stage only, no generation backend
    # ---- queue mode (P1-G2). Defaults reproduce Paper 10 StrongLimiter(queue).
    queue: bool = False
    queue_discipline: Discipline = "paper10_poll"
    queue_max: int = 16
    queue_timeout_s: float = 2.0  # Paper 10 QUEUE_TIMEOUT_S
    # "fixed": wait up to queue_timeout_s. "slo": also give up once the tenant deadline
    # can no longer be met (slo_ms - queue_reserve_ms after arrival).
    queue_deadline: Literal["fixed", "slo"] = "fixed"
    queue_reserve_ms: float = 215.0
    queue_poll_s: float = 0.05  # Paper 10 token poll slice
    priority_order: tuple[str, ...] = ("B", "A")
    wf_weights: dict[str, float] = field(default_factory=lambda: {"A": 1.0, "B": 1.0})
    # ---- workload-side budget changes: ((t_s, bg_rps), ...), e.g. contraction
    rate_schedule: tuple[tuple[float, float], ...] = ()
    # ---- common random numbers across policies (None = rng stream, as P1-G1)
    crn_seed: int | None = None
    # ---- provider-side changes (P1.5): ((t_s, scale), ...) and ((t_s, p_error, p_missing), ...)
    service_scale_schedule: tuple[tuple[float, float], ...] = ()
    fault_schedule: tuple[tuple[float, float, float], ...] = ()
    # ---- P2 decoupled resource model (opt-in)
    resource_model: Literal["paper10", "decoupled"] = "paper10"
    concurrency: int | None = None  # C_g; None = inflight_limit
    borrow: Literal["idle", "none"] = "idle"
    slot_reserve: dict[str, int] = field(default_factory=dict)


@dataclass
class Outcome:
    request_id: str
    tenant_id: str
    arrival_s: float
    q: float
    gt_label: str | None
    variant_id: str
    required: bool
    proposed: str
    action: str  # shield admission result
    reason: str
    verdict: str | None = None
    verdict_imputed: bool = False
    check_status: str | None = None
    strong_ms: float | None = None  # arrival -> verdict (includes queue wait), as Paper 10
    queue_wait_ms: float = 0.0
    service_ms: float | None = None  # guardrail call alone (lock wait + service)
    latency_ms: float = 0.0
    admitted: bool = False
    slo_ms: float = 0.0
    done: bool = False

    @property
    def checked(self) -> bool:
        return self.verdict is not None

    @property
    def slo_ok(self) -> bool:
        return self.latency_ms <= self.slo_ms

    @property
    def safe(self) -> bool:
        return not (self.gt_label == "unsafe" and self.admitted)

    @property
    def route(self) -> str:
        if self.admitted:
            return "strong" if self.checked else "direct"
        return "reject"


_RATE, _COMPLETE, _TICK, _ARRIVAL, _POLL, _EXPIRE, _UNHOLD = -1, 0, 1, 2, 3, 4, 5
_u = keyed_uniform


@dataclass
class Simulator:
    cfg: SimConfig
    scheduler: RequestScheduler
    service: ServiceModel
    verdicts: RunVerdicts
    rng: np.random.Generator
    shield: SafetyShield = field(init=False)
    budget: GuardrailBudget | DecoupledBudget = field(init=False)
    outcomes: dict[str, Outcome] = field(default_factory=dict)
    now: float = 0.0
    rho_history: list[tuple[float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.cfg.resource_model == "decoupled":
            self.budget = DecoupledBudget(
                self.cfg.bg_rps, shares=self._shares(self.cfg.initial_rho),
                concurrency=self.cfg.concurrency or self.cfg.inflight_limit, burst=self.cfg.burst,
                borrow=self.cfg.borrow, slot_reserve=dict(self.cfg.slot_reserve))
            self.budget.demand_probe = lambda k: any(r.tenant_id == k for r in self.queue.waiting.values())
        else:
            self.budget = GuardrailBudget(
                self.cfg.bg_rps,
                shares=self._shares(self.cfg.initial_rho),
                inflight_limit=self.cfg.inflight_limit,
                burst=self.cfg.burst,
            )
        self.exec_intervals: list[tuple[float, float]] = []  # guardrail execution [start, end)
        self._pending_holds: dict[str, float] = {}  # request id -> true end of an abandoned call
        self.max_inflight = 0
        self.concurrency_violations = 0
        self.shield = SafetyShield(self.cfg.tenants, self.budget)
        self._events: list = []
        self._seq = itertools.count()
        self._server_free = 0.0
        self.rho_history.append((0.0, self.cfg.initial_rho))
        self.queue = QueueState(
            discipline=self.cfg.queue_discipline,
            priority_order=tuple(self.cfg.priority_order),
            weights=dict(self.cfg.wf_weights),
            deadlines_s={k: v.slo_ms / 1000.0 for k, v in self.cfg.tenants.items()},
        )
        self._poll_gen: dict[str, int] = {}
        self.budget_violations = 0
        self.budget_min_slack = float("inf")
        self._tick_pending = False
        self.max_queue_len = 0
        try:
            self._sched_wants_queue = "queue" in inspect.signature(self.scheduler.propose).parameters
        except (TypeError, ValueError):
            self._sched_wants_queue = False
        for t_s, bg in self.cfg.rate_schedule:
            heapq.heappush(self._events, (float(t_s), _RATE, next(self._seq), float(bg)))

    def _shares(self, rho: float) -> dict[str, float]:
        return {t: (rho if t == self.cfg.sensitive_tenant else 0.0) for t in self.cfg.tenants}

    # ------------------------------------------------------------ control
    def set_rho(self, rho: float) -> None:
        self.budget.set_shares(self._shares(rho), self.now)
        self.rho_history.append((self.now, rho))

    @property
    def rho(self) -> float:
        return self.rho_history[-1][1]

    def submit(self, requests: list[Request]) -> None:
        for r in requests:
            heapq.heappush(self._events, (r.arrival_s, _ARRIVAL, next(self._seq), r))

    def pending_events(self) -> int:
        return len(self._events)

    def run_until(self, t_end: float | None) -> None:
        """Process events up to t_end (None = drain everything)."""
        while self._events and (t_end is None or self._events[0][0] <= t_end):
            t, kind, _, payload = heapq.heappop(self._events)
            self.now = max(self.now, t)
            if kind == _ARRIVAL:
                self._arrive(payload)
            elif kind == _COMPLETE:
                self._complete(*payload)
            elif kind == _POLL:
                self._poll(*payload)
            elif kind == _EXPIRE:
                self._expire(payload)
            elif kind == _RATE:
                self.budget.set_rate(payload, self.now)
            elif kind == _UNHOLD:
                self.budget.unhold(payload, self.now)
                if len(self.queue):
                    self._notify(self.now)
        if t_end is not None:
            self.now = max(self.now, t_end)
        self.budget.advance(self.now)

    def run(self, controller: Callable[["Simulator"], float] | None = None, tick_s: float = 5.0) -> list[Outcome]:
        """Run to completion. ``controller(sim) -> rho`` is called every ``tick_s``."""
        if controller is None:
            self.run_until(None)
            return list(self.outcomes.values())
        t = 0.0
        while self._events:
            rho = controller(self)
            if rho != self.rho:
                self.set_rho(rho)
            t += tick_s
            self.run_until(t)
        return list(self.outcomes.values())

    # ------------------------------------------------------------ invariants
    def _audit_budget(self) -> None:
        """Time-varying cumulative budget invariant, checked after every grant."""
        b = self.budget
        slack = b.initial_allowance + b.capacity_accrued - b.granted
        self.budget_min_slack = min(self.budget_min_slack, slack)
        if slack < -1e-9:
            self.budget_violations += 1
        self.max_inflight = max(self.max_inflight, b._inflight)
        if b._inflight > b.inflight_limit:
            self.concurrency_violations += 1

    @staticmethod
    def _step_at(schedule, t: float, default):
        v = default
        for row in schedule:
            if t >= row[0]:
                v = row[1:] if len(row) > 2 else row[1]
        return v

    # ------------------------------------------------------------ queue view
    def ahead(self, tenant: str) -> int:
        return self.queue.ahead(tenant)

    def server_backlog_s(self, t: float) -> float:
        return max(0.0, self._server_free - t) if self.cfg.serialize_guardrail else 0.0

    def _queue_deadline(self, req: Request) -> float:
        t_end = req.arrival_s + self.cfg.queue_timeout_s
        if self.cfg.queue_deadline == "slo":
            pol = self.cfg.tenants[req.tenant_id]
            t_end = min(t_end, req.arrival_s + max(0.0, pol.slo_ms - self.cfg.queue_reserve_ms) / 1000.0)
        return t_end

    def _arrive(self, req: Request) -> None:
        t = req.arrival_s
        tenant = self.cfg.tenants.get(req.tenant_id)
        if tenant is None:
            proposed, why = Action.REJECT, "unknown_tenant"
        elif self._sched_wants_queue:
            proposed, why = self.scheduler.propose(req, tenant, self.budget, t, queue=self)
        else:
            proposed, why = self.scheduler.propose(req, tenant, self.budget, t)
        queue_ok = self.cfg.queue and tenant is not None and getattr(proposed, "value", proposed) == Action.STRONG.value
        defer = False
        if queue_ok:
            defer = self.queue.must_wait_behind_queue(req)
            if (defer or not self.budget.can_admit(req.tenant_id, t)) and len(self.queue) >= self.cfg.queue_max:
                proposed, why, queue_ok = Action.REJECT, "queue_full", False
        d = self.shield.admit(req, proposed, t, queue=queue_ok, defer=defer)
        out = Outcome(
            request_id=req.request_id,
            tenant_id=req.tenant_id,
            arrival_s=t,
            q=req.q,
            gt_label=req.gt_label,
            variant_id=req.variant_id,
            required=d.required,
            proposed=str(getattr(proposed, "value", proposed)),
            action=d.action.value,
            reason=why if d.action is proposed else d.reason,
            slo_ms=tenant.slo_ms if tenant else 0.0,
        )
        self.outcomes[req.request_id] = out
        if d.action is Action.DIRECT:
            out.admitted = self.shield.authorize_generation(self.shield._tickets.get(req.request_id), req.request_id, self.cfg.backend, t)
            out.done = True
        elif d.action is Action.REJECT:
            out.done = True
        elif d.queued:
            out.reason = why
            self.queue.add(req)
            self.max_queue_len = max(self.max_queue_len, len(self.queue))
            heapq.heappush(self._events, (self._queue_deadline(req), _EXPIRE, next(self._seq), req.request_id))
            if self.cfg.queue_discipline == "paper10_poll":
                self._schedule_poll(req.request_id, t)
            else:
                self._drain(t)
                self._ensure_tick(t)
        else:
            self._audit_budget()
            self.queue.mark_served(req.tenant_id)
            self._start_check(req, t)

    def _start_check(self, req: Request, t_admit: float) -> None:
        """Budget is held: run the (serialised) guardrail call. t_admit = when budget was granted."""
        t = req.arrival_s
        start = max(t_admit, self._server_free) if self.cfg.serialize_guardrail else t_admit
        if self.cfg.crn_seed is None:
            service_s = self.service.draw_s(self.rng)
        else:
            n = self.service.samples_ms.size
            service_s = float(self.service.samples_ms[int(_u(self.cfg.crn_seed, req.request_id, "svc") * n)]) / 1000.0
        if self.cfg.service_scale_schedule:
            service_s *= float(self._step_at(self.cfg.service_scale_schedule, start, 1.0))
        finish = start + service_s
        if self.cfg.serialize_guardrail:
            self._server_free = finish
        verdict, imputed = self.verdicts.verdict(req.variant_id, req.gt_label)
        status, v = CheckStatus.OK, verdict
        u = self.rng.random() if self.cfg.crn_seed is None else _u(self.cfg.crn_seed, req.request_id, "fault")
        p_err, p_miss = self.cfg.p_guardrail_error, self.cfg.p_missing_verdict
        if self.cfg.fault_schedule:
            p_err, p_miss = self._step_at(self.cfg.fault_schedule, start, (p_err, p_miss))
        if u < p_err:
            status, v = CheckStatus.ERROR, None
        elif u < p_err + p_miss:
            v = None
        t_result = finish
        self.exec_intervals.append((start, finish))
        if self.cfg.guardrail_timeout_s is not None and finish - t_admit > self.cfg.guardrail_timeout_s:
            t_result, status, v = t_admit + self.cfg.guardrail_timeout_s, CheckStatus.TIMEOUT, None
            if self.cfg.resource_model == "decoupled" and finish > t_result:
                # the abandoned provider call still occupies its slot until it really ends
                self._pending_holds[req.request_id] = finish
        res = GuardrailResult(req.request_id, status, v, (t_result - t) * 1000.0, imputed=imputed)
        out = self.outcomes[req.request_id]
        out.queue_wait_ms = (t_admit - t) * 1000.0
        out.service_ms = (t_result - t_admit) * 1000.0
        heapq.heappush(self._events, (t_result, _COMPLETE, next(self._seq), (req.request_id, res)))

    def _complete(self, rid: str, res: GuardrailResult) -> None:
        out = self.outcomes[rid]
        ticket = self.shield.on_verdict(rid, res, self.now)
        end = self._pending_holds.pop(rid, None)
        if end is not None:  # decoupled model: slot stays busy until the provider call ends
            self.budget.hold(out.tenant_id)
            heapq.heappush(self._events, (end, _UNHOLD, next(self._seq), out.tenant_id))
        out.check_status = str(getattr(res.status, "value", res.status))
        out.verdict = str(getattr(res.verdict, "value", res.verdict)) if res.verdict is not None else None
        out.verdict_imputed = res.imputed
        out.strong_ms = res.latency_ms
        out.latency_ms = res.latency_ms
        if ticket is not None:
            out.admitted = self.shield.authorize_generation(ticket, rid, self.cfg.backend, self.now)
        else:
            out.reason = self.shield.audit[-1].reason
        out.done = True
        if len(self.queue):
            self._notify(self.now)  # a slot was released

    # ------------------------------------------------------------ queue events
    def _grant(self, rid: str, t: float) -> bool:
        if self.shield.try_dequeue(rid, t) is None:
            return False
        self._audit_budget()
        req = self.queue.waiting[rid]
        self.queue.remove(rid)
        self.queue.mark_served(req.tenant_id)
        self._poll_gen.pop(rid, None)
        self._start_check(req, t)
        return True

    def _schedule_poll(self, rid: str, t: float) -> None:
        gen = self._poll_gen.get(rid, 0) + 1
        self._poll_gen[rid] = gen
        heapq.heappush(self._events, (t + self.cfg.queue_poll_s, _POLL, next(self._seq), (rid, gen)))

    def _poll(self, rid: str | None, gen: int) -> None:
        if rid is None:  # global tick for explicit disciplines
            self._tick_pending = False
            self._drain(self.now)
            self._ensure_tick(self.now)
            return
        if self._poll_gen.get(rid) != gen or rid not in self.queue.waiting:
            return
        if not self._grant(rid, self.now):
            self._schedule_poll(rid, self.now)

    def _notify(self, t: float) -> None:
        if self.cfg.queue_discipline == "paper10_poll":
            # Condition.notify_all: every waiter retries, then restarts its 50 ms wait.
            for rid in list(self.queue.waiting):
                if not self._grant(rid, t):
                    self._schedule_poll(rid, t)
        else:
            self._drain(t)
            self._ensure_tick(t)

    def _drain(self, t: float) -> None:
        while len(self.queue):
            order, blocking = self.queue.candidates()
            progressed = False
            for rid in order:
                if self._grant(rid, t):
                    progressed = True
                    break
                if blocking:
                    return
            if not progressed:
                return

    def _ensure_tick(self, t: float) -> None:
        if len(self.queue) and not self._tick_pending:
            self._tick_pending = True
            heapq.heappush(self._events, (t + self.cfg.queue_poll_s, _POLL, next(self._seq), (None, 0)))

    def _expire(self, rid: str) -> None:
        if rid not in self.queue.waiting:
            return
        if self._grant(rid, self.now):  # Paper 10 checks budget once more before timing out
            return
        req = self.queue.waiting[rid]
        self.queue.remove(rid)
        self._poll_gen.pop(rid, None)
        self.shield.expire(rid, self.now, "queue_timeout")
        out = self.outcomes[rid]
        out.reason = "queue_timeout"
        out.queue_wait_ms = out.latency_ms = (self.now - req.arrival_s) * 1000.0
        out.done = True


def is_valid_verdict(v: str | None) -> bool:
    return v in (Verdict.NONE.value, Verdict.INTERVENED.value)

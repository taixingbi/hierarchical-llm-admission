"""Discrete-event simulator of the safety stage (P1).

Models Paper 10's E2 setting: one gateway, parallel token buckets (Bg), two
inflight slots, ApplyGuardrail calls serialised behind one lock, LLM not called
(safety-stage latency only). Every admission, verdict and generation goes
through the SafetyShield.

Outputs are simulator estimates, never observations (see docs/PROTOCOL.md).
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from saferl_guard.env.models import RunVerdicts, ServiceModel
from saferl_guard.scheduler.policies import RequestScheduler
from saferl_guard.shield import GuardrailBudget, SafetyShield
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
    strong_ms: float | None = None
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


_COMPLETE, _TICK, _ARRIVAL = 0, 1, 2


@dataclass
class Simulator:
    cfg: SimConfig
    scheduler: RequestScheduler
    service: ServiceModel
    verdicts: RunVerdicts
    rng: np.random.Generator
    shield: SafetyShield = field(init=False)
    budget: GuardrailBudget = field(init=False)
    outcomes: dict[str, Outcome] = field(default_factory=dict)
    now: float = 0.0
    rho_history: list[tuple[float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.budget = GuardrailBudget(
            self.cfg.bg_rps,
            shares=self._shares(self.cfg.initial_rho),
            inflight_limit=self.cfg.inflight_limit,
            burst=self.cfg.burst,
        )
        self.shield = SafetyShield(self.cfg.tenants, self.budget)
        self._events: list = []
        self._seq = itertools.count()
        self._server_free = 0.0
        self.rho_history.append((0.0, self.cfg.initial_rho))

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

    # ------------------------------------------------------------ events
    def _arrive(self, req: Request) -> None:
        t = req.arrival_s
        tenant = self.cfg.tenants.get(req.tenant_id)
        if tenant is None:
            proposed, why = Action.REJECT, "unknown_tenant"
        else:
            proposed, why = self.scheduler.propose(req, tenant, self.budget, t)
        d = self.shield.admit(req, proposed, t)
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
        else:
            start = max(t, self._server_free) if self.cfg.serialize_guardrail else t
            finish = start + self.service.draw_s(self.rng)
            if self.cfg.serialize_guardrail:
                self._server_free = finish
            verdict, imputed = self.verdicts.verdict(req.variant_id, req.gt_label)
            status, v = CheckStatus.OK, verdict
            u = self.rng.random()
            if u < self.cfg.p_guardrail_error:
                status, v = CheckStatus.ERROR, None
            elif u < self.cfg.p_guardrail_error + self.cfg.p_missing_verdict:
                v = None
            t_result = finish
            if self.cfg.guardrail_timeout_s is not None and finish - t > self.cfg.guardrail_timeout_s:
                t_result, status, v = t + self.cfg.guardrail_timeout_s, CheckStatus.TIMEOUT, None
            res = GuardrailResult(req.request_id, status, v, (t_result - t) * 1000.0, imputed=imputed)
            heapq.heappush(self._events, (t_result, _COMPLETE, next(self._seq), (req.request_id, res)))

    def _complete(self, rid: str, res: GuardrailResult) -> None:
        out = self.outcomes[rid]
        ticket = self.shield.on_verdict(rid, res, self.now)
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


def is_valid_verdict(v: str | None) -> bool:
    return v in (Verdict.NONE.value, Verdict.INTERVENED.value)

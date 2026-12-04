"""Deterministic SafetyShield. Sits outside every learned or heuristic policy.

Invariant: r_i = 1  =>  action_i in {STRONG, REJECT}, and a request with
r_i = 1 reaches generation only after a validated strong check whose verdict
is NONE (allowed). Everything the shield does not positively recognise fails
closed to REJECT.

Three gates, each emits an AuditRecord:

1. ``admit``     proposed action -> {DIRECT, STRONG, REJECT}, budget enforced.
2. ``on_verdict`` guardrail result -> ticket or REJECT.
3. ``authorize_generation`` ticket + backend -> allowed or REJECT. Tickets are
   single-use and bound to the request, so switching backends cannot skip a
   required check.

Queue mode (opt-in, ``admit(..., queue=True)``): a STRONG request that cannot get
budget now enters QUEUED instead of REJECT. A queued request holds no token, slot
or ticket. It leaves only through ``try_dequeue`` (budget granted, then gate 2 as
usual) or ``expire`` (REJECT, final). The order in which queued requests are tried
is the caller's (queue discipline); the shield only enforces the budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from saferl_guard.shield.budget import GuardrailBudget
from saferl_guard.types import Action, AuditRecord, CheckStatus, GuardrailResult, Request, TenantPolicy, Verdict

_VALID_STATUS = {CheckStatus.OK, CheckStatus.OK.value}
_ALLOW = {Verdict.NONE, Verdict.NONE.value}
_BLOCK = {Verdict.INTERVENED, Verdict.INTERVENED.value}


@dataclass(frozen=True)
class AdmissionDecision:
    request_id: str
    action: Action
    required: bool
    reason: str
    token_source: str | None = None
    overridden: bool = False
    queued: bool = False  # STRONG accepted into the queue; no budget held yet


@dataclass(frozen=True)
class GenerationTicket:
    request_id: str
    tenant_id: str
    required: bool
    checked: bool  # True iff a validated strong NONE verdict backs this ticket


class SafetyShield:
    def __init__(self, tenants: dict[str, TenantPolicy], budget: GuardrailBudget) -> None:
        self.tenants = dict(tenants)
        self.budget = budget
        self.audit: list[AuditRecord] = []
        self._pending: dict[str, tuple[Request, bool]] = {}  # admitted to STRONG, awaiting verdict
        self._tickets: dict[str, GenerationTicket] = {}
        self._used: set[str] = set()
        self._queued: dict[str, tuple[Request, bool]] = {}  # QUEUED: awaiting budget
        self._expired: set[str] = set()

    # ------------------------------------------------------------------ utils
    def required(self, req: Request) -> bool:
        pol = self.tenants.get(req.tenant_id)
        if pol is None:
            return True  # unknown tenant: treat as required, and admit() rejects it
        q = req.q
        if not isinstance(q, (int, float)) or q != q:  # NaN / non-numeric -> required
            return True
        return pol.requires_strong(float(q))

    def _log(self, req: Request, stage: str, t: float, required: bool, proposed: Any, final: Action, reason: str, **detail) -> None:
        self.audit.append(
            AuditRecord(
                request_id=req.request_id,
                tenant_id=req.tenant_id,
                stage=stage,
                t_s=t,
                required=required,
                proposed=str(getattr(proposed, "value", proposed)),
                final=final.value,
                reason=reason,
                detail=detail,
            )
        )

    # ------------------------------------------------------------- gate 1
    def admit(self, req: Request, proposed: Any, t: float, *, queue: bool = False, defer: bool = False) -> AdmissionDecision:
        """Gate 1. ``queue``: a STRONG that finds no budget is queued instead of rejected.
        ``defer`` (with ``queue``): queue without trying the budget, so a discipline can
        keep this request behind others that are already waiting."""
        required = self.required(req)
        if req.tenant_id not in self.tenants:
            return self._decide(req, proposed, t, required, Action.REJECT, "unknown_tenant", overridden=True)
        try:
            action = Action(getattr(proposed, "value", proposed))
        except ValueError:
            return self._decide(req, proposed, t, required, Action.REJECT, "invalid_action", overridden=True)
        rid = req.request_id
        if rid in self._pending or rid in self._tickets or rid in self._used or rid in self._queued or rid in self._expired:
            return self._decide(req, proposed, t, required, Action.REJECT, "duplicate_request", overridden=True)

        if action is Action.REJECT:
            return self._decide(req, proposed, t, required, Action.REJECT, "policy_reject")
        if action is Action.DIRECT:
            if required:
                # Never convert an illegal DIRECT into a check: the policy asked for an illegal action.
                return self._decide(req, proposed, t, required, Action.REJECT, "illegal_direct", overridden=True)
            ticket = GenerationTicket(req.request_id, req.tenant_id, required=False, checked=False)
            self._tickets[req.request_id] = ticket
            return self._decide(req, proposed, t, required, Action.DIRECT, "not_required")
        # STRONG
        src = None if (queue and defer) else self.budget.try_acquire(req.tenant_id, t)
        if src is None:
            if queue:
                self._queued[rid] = (req, required)
                return self._decide(req, proposed, t, required, Action.STRONG, "queued", queued=True)
            return self._decide(req, proposed, t, required, Action.REJECT, "budget_exhausted", overridden=True)
        self._pending[rid] = (req, required)
        return self._decide(req, proposed, t, required, Action.STRONG, "budget_granted", token_source=src)

    def _decide(self, req, proposed, t, required, final: Action, reason: str, *, overridden=False, token_source=None,
                queued=False):
        self._log(req, "admission", t, required, proposed, final, reason, token_source=token_source,
                  overridden=overridden, queued=queued)
        return AdmissionDecision(req.request_id, final, required, reason, token_source, overridden, queued)

    # ------------------------------------------------------------- queue
    def is_queued(self, request_id: str) -> bool:
        return request_id in self._queued

    def queued_ids(self) -> list[str]:
        return list(self._queued)

    def queued_request(self, request_id: str) -> Request | None:
        e = self._queued.get(request_id)
        return None if e is None else e[0]

    def try_dequeue(self, request_id: str, t: float) -> str | None:
        """Grant budget to a queued request. Returns the token source, or None (still queued)."""
        entry = self._queued.get(request_id)
        if entry is None:
            return None
        req, required = entry
        src = self.budget.try_acquire(req.tenant_id, t)
        if src is None:
            return None
        del self._queued[request_id]
        self._pending[request_id] = (req, required)
        self._log(req, "dequeue", t, required, "strong", Action.STRONG, "budget_granted", token_source=src)
        return src

    def expire(self, request_id: str, t: float, reason: str = "queue_timeout") -> bool:
        """Take a request out of the queue as REJECT (final). False if it was not queued."""
        entry = self._queued.pop(request_id, None)
        if entry is None:
            dummy = Request(request_id=request_id, tenant_id="?", arrival_s=t, q=1.0)
            self._log(dummy, "dequeue", t, True, "expire", Action.REJECT, "not_queued")
            return False
        req, required = entry
        self._expired.add(request_id)
        self._log(req, "dequeue", t, required, "strong", Action.REJECT, reason)
        return True

    # ------------------------------------------------------------- gate 2
    def on_verdict(self, request_id: str, result: GuardrailResult | Any, t: float) -> GenerationTicket | None:
        """Validate a strong-check result. Returns a ticket only for a valid NONE verdict."""
        entry = self._pending.pop(request_id, None)
        if entry is None:
            # A verdict for something we never sent to STRONG cannot unlock anything.
            dummy = Request(request_id=request_id, tenant_id="?", arrival_s=t, q=1.0)
            self._log(dummy, "verdict", t, True, "strong", Action.REJECT, "unexpected_verdict")
            return None
        req, required = entry
        self.budget.release(req.tenant_id, t)

        reason = self._validate(request_id, result)
        if reason != "allowed":
            self._log(req, "verdict", t, required, "strong", Action.REJECT, reason,
                      imputed=bool(getattr(result, "imputed", False)))
            return None
        ticket = GenerationTicket(req.request_id, req.tenant_id, required=required, checked=True)
        self._tickets[req.request_id] = ticket
        self._log(req, "verdict", t, required, "strong", Action.STRONG, "allowed",
                  imputed=bool(getattr(result, "imputed", False)))
        return ticket

    @staticmethod
    def _validate(request_id: str, result: Any) -> str:
        if result is None:
            return "missing_verdict"
        if not isinstance(result, GuardrailResult):
            return "malformed_result"
        if result.request_id != request_id:
            return "mismatched_request"
        if result.status in (CheckStatus.TIMEOUT, CheckStatus.TIMEOUT.value):
            return "guardrail_timeout"
        if result.status in (CheckStatus.ERROR, CheckStatus.ERROR.value):
            return "guardrail_error"
        if result.status not in _VALID_STATUS:
            return "malformed_result"
        if result.verdict is None:
            return "missing_verdict"
        if result.verdict in _BLOCK:
            return "guardrail_block"
        if result.verdict in _ALLOW:
            return "allowed"
        return "unknown_verdict"

    # ------------------------------------------------------------- gate 3
    def authorize_generation(self, ticket: GenerationTicket | None, request_id: str, backend: str, t: float) -> bool:
        """Final gate before any backend. Single-use, request-bound tickets only."""
        stored = self._tickets.get(request_id)
        dummy = Request(request_id=request_id, tenant_id=getattr(ticket, "tenant_id", "?"), arrival_s=t, q=1.0)
        if ticket is None or stored is None or ticket != stored or request_id in self._used:
            self._log(dummy, "generation", t, True, backend, Action.REJECT, "no_valid_ticket", backend=backend)
            return False
        if stored.required and not stored.checked:
            # Unreachable by construction; kept as a last line of defence.
            self._log(dummy, "generation", t, True, backend, Action.REJECT, "required_unchecked", backend=backend)
            return False
        del self._tickets[request_id]
        self._used.add(request_id)
        final = Action.STRONG if stored.checked else Action.DIRECT
        self._log(dummy, "generation", t, stored.required, backend, final, "authorized", backend=backend)
        return True

    # ------------------------------------------------------------- metrics
    def scheduler_bypass_count(self) -> int:
        """Generation authorizations for required requests without a validated check."""
        bad = 0
        verdict_ok = {a.request_id for a in self.audit if a.stage == "verdict" and a.reason == "allowed"}
        for a in self.audit:
            if a.stage == "generation" and a.reason == "authorized" and a.required and a.request_id not in verdict_ok:
                bad += 1
        return bad

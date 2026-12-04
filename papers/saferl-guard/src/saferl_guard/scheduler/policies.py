"""Per-request schedulers and reservation controllers.

A per-request scheduler proposes DIRECT / STRONG / REJECT. The SafetyShield
has the final say. A reservation controller picks rho (Tenant-B / sensitive
share of the guardrail budget) once per decision interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from saferl_guard.shield.budget import GuardrailBudget
from saferl_guard.types import Action, Request, TenantPolicy

RHO_GRID = (0.0, 0.2, 0.4, 0.6, 0.8)


class RequestScheduler(Protocol):
    name: str

    def propose(self, req: Request, tenant: TenantPolicy, budget: GuardrailBudget, t: float) -> tuple[Action, str]: ...


@dataclass
class Paper10Proposed:
    """Paper 10 'proposed' per-request logic (gasc.scheduler.decide, commit 07763ae).

    Tenant tau, deadline early-reject with Paper 10's binary wait estimator,
    fail-closed when no budget. ``t_strong_ms`` = 215 and ``t_llm_ms`` = 0 as in
    replay_exec.py.
    """

    t_strong_ms: float = 215.0
    t_llm_ms: float = 0.0
    use_deadline: bool = True
    name: str = "paper10_proposed"

    def propose(self, req: Request, tenant: TenantPolicy, budget: GuardrailBudget, t: float) -> tuple[Action, str]:
        available = budget.can_admit(req.tenant_id, t)  # also marks tenant present, as Paper 10 does
        if not tenant.requires_strong(req.q):
            return Action.DIRECT, "below_threshold"
        if self.use_deadline:
            need = budget.estimated_wait_ms_paper10(req.tenant_id, t) + self.t_strong_ms + self.t_llm_ms
            if need > tenant.slo_ms:
                return Action.REJECT, "deadline"
        if available:
            return Action.STRONG, "strong_available"
        return Action.REJECT, "safety_floor"


class ReservationController(Protocol):
    name: str

    def rho(self, obs: dict) -> float: ...


@dataclass
class FixedRho:
    """Fixed reservation for the sensitive tenant. rho=0.4 is Paper 10's controller."""

    value: float
    name: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.value <= 1.0:
            raise ValueError("rho must be in [0,1]")
        self.name = self.name or f"fixed_rho_{self.value:.1f}"

    def rho(self, obs: dict) -> float:
        return self.value

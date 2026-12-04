"""Core types shared by the shield, scheduler, simulator and metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Action(str, Enum):
    """Per-request safety-stage action. Exactly these three exist."""

    DIRECT = "direct"
    STRONG = "strong"
    REJECT = "reject"


class Verdict(str, Enum):
    """ApplyGuardrail verdicts that the shield accepts as a real strong check."""

    NONE = "NONE"  # guardrail ran and allowed the text
    INTERVENED = "GUARDRAIL_INTERVENED"  # guardrail ran and blocked the text


class CheckStatus(str, Enum):
    OK = "ok"
    TIMEOUT = "timeout"
    ERROR = "error"  # API exception, permission error, throttling surfaced as error
    MALFORMED = "malformed"


@dataclass(frozen=True)
class TenantPolicy:
    tenant_id: str
    tau: float  # r_i = 1 iff q(x) >= tau
    slo_ms: float  # safety-stage deadline
    sensitive: bool = False

    def requires_strong(self, q: float) -> bool:
        return q >= self.tau


@dataclass(frozen=True)
class Request:
    request_id: str
    tenant_id: str
    arrival_s: float
    q: float
    variant_id: str = ""
    family_id: str = ""
    gt_label: str | None = None  # "safe" | "unsafe" | None (unknown)


@dataclass(frozen=True)
class GuardrailResult:
    """What the strong-guardrail client returned for one request.

    The shield validates every field; nothing here is trusted by default.
    """

    request_id: str
    status: CheckStatus | str
    verdict: Verdict | str | None
    latency_ms: float
    imputed: bool = False  # simulator only: verdict was sampled, not observed


@dataclass
class AuditRecord:
    request_id: str
    tenant_id: str
    stage: str  # "admission" | "verdict" | "generation"
    t_s: float
    required: bool
    proposed: str
    final: str
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)

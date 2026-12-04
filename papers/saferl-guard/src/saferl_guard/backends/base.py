"""Backend adapter contract (P2/P3). Interface only: no live client exists yet.

Every adapter call must carry a GenerationTicket already accepted by
``SafetyShield.authorize_generation``; adapters never decide safety.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from saferl_guard.shield.shield import GenerationTicket


@dataclass(frozen=True)
class InferenceRequest:
    request_id: str
    tenant_id: str
    model_id: str  # exact id; adapters must not substitute another model or region
    messages: list[dict]
    max_tokens: int
    temperature: float = 0.0
    stream: bool = True


@dataclass
class BackendResult:
    request_id: str
    backend: str
    model_id: str
    region: str | None
    start_s: float
    end_s: float
    ttft_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    status: str  # ok | throttled | error | timeout | model_mismatch | access_denied | quota_exhausted
    error: str | None = None
    retries: int = 0
    est_cost_usd: float | None = None
    provenance: dict = field(default_factory=dict)  # served model id, server version, request ids

    @property
    def latency_ms(self) -> float:
        return (self.end_s - self.start_s) * 1000.0


@dataclass(frozen=True)
class BackendHealth:
    backend: str
    healthy: bool
    observed_at_s: float
    queue_waiting: float | None = None
    running: float | None = None
    kv_cache_usage: float | None = None
    gpu_util: float | None = None
    detail: str = ""


@dataclass(frozen=True)
class BackendCapabilities:
    backend: str
    model_id: str
    region: str | None
    max_context: int | None
    streaming: bool
    quota_rpm: int | None = None  # account limit, NOT measured capacity
    quota_tpm: int | None = None


class BackendAdapter(Protocol):
    name: str

    async def infer(self, request: InferenceRequest, ticket: GenerationTicket) -> BackendResult: ...

    def health(self) -> BackendHealth: ...

    def capabilities(self) -> BackendCapabilities: ...

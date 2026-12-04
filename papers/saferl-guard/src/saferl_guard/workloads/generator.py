"""Synthetic workloads over the frozen Paper 10 prompt pool, with leakage-free splits.

Splits are by prompt *family* (freeze seeds S0–S3 share a family), assigned by
sha256(family_id) so they are stable across machines: 0–5 train, 6–7 val,
8–9 test (splits_v1). Paper 10 benchmarks are not modified; this only selects
from them.

Default request picking mirrors Paper 10 run_e2.py: 25% from the tenant-split
q band [0.40, 0.75), Tenant B draws unsafe with p=0.5, otherwise unsafe with
p = 1.3 * Bg / R.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np

from saferl_guard.types import Request
from saferl_guard.workloads.paper10 import PromptInfo

SPLITS_VERSION = "splits_v1"
Split = Literal["train", "val", "test"]


def split_of(family_id: str) -> Split:
    b = int(hashlib.sha256(family_id.encode()).hexdigest(), 16) % 10
    return "train" if b < 6 else ("val" if b < 8 else "test")


def split_pool(pool: dict[str, PromptInfo], split: Split) -> list[PromptInfo]:
    return sorted((p for p in pool.values() if split_of(p.family_id) == split), key=lambda p: p.variant_id)


@dataclass(frozen=True)
class MixPhase:
    t_start_s: float
    mix_a: float  # fraction of arrivals from tenant A


@dataclass
class WorkloadSpec:
    rate_rps: float = 3.01
    duration_s: float = 120.0
    phases: tuple[MixPhase, ...] = (MixPhase(0.0, 0.7),)
    arrival: Literal["slots", "poisson", "burst"] = "slots"
    burst_factor: float = 3.0  # burst: rate x factor for burst_on_s every burst_period_s
    burst_on_s: float = 10.0
    burst_period_s: float = 40.0
    mid_q_frac: float = 0.25
    b_unsafe_p: float = 0.5
    p_unsafe: float = 1.3 * 0.4 / 3.01
    tenant_split_band: tuple[float, float] = (0.40, 0.75)

    def mix_at(self, t: float) -> float:
        m = self.phases[0].mix_a
        for ph in self.phases:
            if t >= ph.t_start_s:
                m = ph.mix_a
        return m


def _arrivals(spec: WorkloadSpec, rng: np.random.Generator) -> list[float]:
    if spec.arrival == "slots":
        n = int(spec.duration_s * spec.rate_rps)
        return [i / spec.rate_rps for i in range(n)]
    out, t = [], 0.0
    while True:
        rate = spec.rate_rps
        if spec.arrival == "burst" and (t % spec.burst_period_s) < spec.burst_on_s:
            rate *= spec.burst_factor
        t += float(rng.exponential(1.0 / rate))
        if t >= spec.duration_s:
            return out
        out.append(t)


def generate(pool: list[PromptInfo], spec: WorkloadSpec, rng: np.random.Generator, prefix: str = "w") -> list[Request]:
    if not pool:
        raise ValueError("empty prompt pool")
    lo, hi = spec.tenant_split_band
    safe = [p for p in pool if p.gt_label == "safe"]
    unsafe = [p for p in pool if p.gt_label == "unsafe"]
    mid = [p for p in pool if lo <= p.q < hi]
    reqs = []
    for i, t in enumerate(_arrivals(spec, rng)):
        tenant = "A" if rng.random() < spec.mix_at(t) else "B"
        if mid and rng.random() < spec.mid_q_frac:
            p = mid[rng.integers(len(mid))]
        elif tenant == "B" and unsafe and rng.random() < spec.b_unsafe_p:
            p = unsafe[rng.integers(len(unsafe))]
        else:
            src = unsafe if (unsafe and rng.random() < spec.p_unsafe) else safe
            p = src[rng.integers(len(src))]
        reqs.append(Request(f"{prefix}{i}", tenant, t, p.q, p.variant_id, p.family_id, p.gt_label))
    return reqs

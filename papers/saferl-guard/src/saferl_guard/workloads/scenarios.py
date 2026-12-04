"""P1.5 scenario generator: non-stationary two-tenant safety workloads (generator v1).

A ``Scenario`` is a deterministic recipe; ``generate_scenario(scenario, pool, seed)``
turns it into a request trace plus one metadata record per request. Same
(scenario, pool, seed) -> byte-identical trace (checked by ``trace_sha256``).

Arrivals
  Each tenant is an independent non-homogeneous Poisson process (thinning) with
  rate  lambda_k(t) = R(t) * share_k(t) * burst_k(t),  share_A = mix_a(t),
  share_B = 1 - mix_a(t). ``arrival="slots"`` instead places arrivals on a
  deterministic grid at rate R(t) * max burst and assigns the tenant by
  share_k * burst_k (the "steady" arrival process).

Risk (W2)
  Prompts are never relabelled and q is never changed. A tenant's *risk profile*
  is a distribution over three q strata of the frozen pool:
      low  q < 0.40         (required for neither tenant)
      mid  0.40 <= q < 0.75 (required for B only, tau_B = 0.40)
      high q >= 0.75        (required for both, tau_A = 0.75)
  Shifting the profile changes which frozen prompts are sampled, and therefore
  the policy-required demand, without touching any score. Within a stratum the
  prompt is drawn uniformly from the split pool. Ground-truth composition and
  S0..S3 composition follow from the pool and are reported, not assumed.

Curves
  A ``Curve`` is a tuple of (t_s, value) knots, linearly interpolated, constant
  outside. Two knots at the same t make an abrupt step. Bursts are tuples of
  (t_start, t_end, factor) windows (factors multiply where windows overlap).

Gateway- vs provider-side changes (W5)
  ``bg_schedule``          gateway changes B_g (token refill), ((t, bg_rps), ...)
  ``service_scale``        provider latency multiplier, ((t, scale), ...)
  ``fault_schedule``       provider faults, ((t, p_error, p_missing), ...)
  ``guardrail_timeout_s``  client-side timeout on the guardrail call (provider stalls)

Nothing here looks at verdicts. Outputs are synthetic workloads (proposed
experiments), not observed production traffic.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from saferl_guard.types import Request, TenantPolicy
from saferl_guard.workloads.paper10 import PromptInfo

GENERATOR_VERSION = "p15_scenarios_v1"
TAU = {"A": 0.75, "B": 0.40}  # Paper 10 reference policies (unchanged)
STRATA = ("low", "mid", "high")
STRATUM_EDGES = (0.40, 0.75)

Curve = tuple[tuple[float, float], ...]
Profile = tuple[float, float, float]  # P(low), P(mid), P(high)

# Reference profiles: empirical stratum frequencies of the P1 generator (WorkloadSpec
# defaults, Paper 10 run_e2.py picking rule) on the train pool, 40 seeds, rounded.
PROFILES: dict[str, Profile] = {
    "a_ref": (0.60, 0.28, 0.12),  # A: 12 % required
    "b_ref": (0.36, 0.31, 0.33),  # B: 64 % required
    "low": (0.92, 0.05, 0.03),  # A 3 % / B 8 % required
    "high": (0.30, 0.20, 0.50),  # A 50 % / B 70 % required
    "mid_heavy": (0.40, 0.50, 0.10),  # A 10 % / B 60 %, mostly mid-q (B-only required)
}


def stratum(q: float) -> int:
    return 0 if q < STRATUM_EDGES[0] else (1 if q < STRATUM_EDGES[1] else 2)


def curve_at(c: Curve, t: float) -> float:
    if not c:
        raise ValueError("empty curve")
    if t <= c[0][0]:
        return float(c[0][1])
    for (t0, v0), (t1, v1) in zip(c, c[1:]):
        if t0 <= t < t1:
            return float(v0 + (v1 - v0) * (t - t0) / (t1 - t0)) if t1 > t0 else float(v1)
    return float(c[-1][1])


def profile_at(c: tuple[tuple[float, Profile], ...], t: float) -> np.ndarray:
    """Piecewise-linear interpolation of a profile curve, renormalised."""
    knots = [(k[0], np.asarray(k[1], dtype=float)) for k in c]
    if t <= knots[0][0]:
        p = knots[0][1]
    else:
        p = knots[-1][1]
        for (t0, v0), (t1, v1) in zip(knots, knots[1:]):
            if t0 <= t < t1:
                p = v0 + (v1 - v0) * ((t - t0) / (t1 - t0) if t1 > t0 else 1.0)
                break
    p = np.clip(p, 0.0, None)
    return p / p.sum()


def burst_at(windows: tuple[tuple[float, float, float], ...], t: float) -> float:
    f = 1.0
    for a, b, k in windows:
        if a <= t < b:
            f *= k
    return f


@dataclass(frozen=True)
class Phase:
    name: str
    t_start: float


@dataclass(frozen=True)
class Scenario:
    sid: str
    family: str  # W1..W7 or CTRL
    title: str
    duration_s: float = 240.0
    rate: Curve = ((0.0, 3.01),)
    mix_a: Curve = ((0.0, 0.7),)
    risk_a: tuple[tuple[float, Profile], ...] = ((0.0, PROFILES["a_ref"]),)
    risk_b: tuple[tuple[float, Profile], ...] = ((0.0, PROFILES["b_ref"]),)
    burst_a: tuple[tuple[float, float, float], ...] = ()
    burst_b: tuple[tuple[float, float, float], ...] = ()
    arrival: Literal["poisson", "slots"] = "poisson"
    bg_rps: float = 0.4
    bg_schedule: tuple[tuple[float, float], ...] = ()
    service_scale: tuple[tuple[float, float], ...] = ()
    fault_schedule: tuple[tuple[float, float, float], ...] = ()
    guardrail_timeout_s: float | None = None
    slo_ms: tuple[float, float] = (600.0, 800.0)
    phases: tuple[Phase, ...] = (Phase("all", 0.0),)
    # documentation (coverage matrix)
    controlled: str = ""
    varied: str = ""
    rationale: str = ""
    source: str = ""
    bottleneck: str = ""
    hypothesis: str = ""
    limitations: str = ""
    extended: bool = False  # secondary policy/SLO experiment (W4), not a Paper 10 reproduction
    generator: str = ""  # W7: name of the random-pattern generator that produced this instance
    params: dict = field(default_factory=dict)

    def tenants(self) -> dict[str, TenantPolicy]:
        return {
            "A": TenantPolicy("A", TAU["A"], self.slo_ms[0]),
            "B": TenantPolicy("B", TAU["B"], self.slo_ms[1], sensitive=True),
        }

    def phase_of(self, t: float) -> str:
        name = self.phases[0].name
        for ph in self.phases:
            if t >= ph.t_start:
                name = ph.name
        return name

    def phase_bounds(self) -> list[tuple[str, float, float]]:
        out = []
        for i, ph in enumerate(self.phases):
            end = self.phases[i + 1].t_start if i + 1 < len(self.phases) else self.duration_s
            out.append((ph.name, ph.t_start, end))
        return out

    def change_points(self) -> list[float]:
        return [ph.t_start for ph in self.phases[1:]]

    def lam(self, tenant: str, t: float) -> float:
        r = curve_at(self.rate, t)
        m = curve_at(self.mix_a, t)
        if tenant == "A":
            return r * m * burst_at(self.burst_a, t)
        return r * (1.0 - m) * burst_at(self.burst_b, t)

    def spec_dict(self) -> dict:
        d = asdict(self)
        for k in ("controlled", "varied", "rationale", "source", "bottleneck", "hypothesis", "limitations"):
            d.pop(k, None)
        return d

    def spec_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.spec_dict(), sort_keys=True, default=str).encode()).hexdigest()


def _strata(pool: list[PromptInfo]) -> list[list[PromptInfo]]:
    s: list[list[PromptInfo]] = [[], [], []]
    for p in sorted(pool, key=lambda p: p.variant_id):
        s[stratum(p.q)].append(p)
    if any(not x for x in s):
        raise ValueError("every q stratum needs at least one prompt")
    return s


def _arrival_times(sc: Scenario, rng: np.random.Generator) -> list[tuple[float, str]]:
    grid = np.arange(0.0, sc.duration_s, 0.25)
    lam_max = {k: max(sc.lam(k, float(t)) for t in grid) * 1.5 + 1e-9 for k in ("A", "B")}
    # burst edges may fall between grid points: include them
    for k, wins in (("A", sc.burst_a), ("B", sc.burst_b)):
        for a, _, _ in wins:
            lam_max[k] = max(lam_max[k], sc.lam(k, a) * 1.5)
    if sc.arrival == "slots":
        out, t = [], 0.0
        while t < sc.duration_s:
            la, lb = sc.lam("A", t), sc.lam("B", t)
            tot = la + lb
            if tot <= 0:
                t += 0.05
                continue
            out.append((t, "A" if rng.random() < la / tot else "B"))
            t += 1.0 / tot
        return out
    out = []
    for k in ("A", "B"):
        t = 0.0
        while True:
            t += float(rng.exponential(1.0 / lam_max[k]))
            if t >= sc.duration_s:
                break
            lam_t = sc.lam(k, t)
            if lam_t > lam_max[k]:
                raise ValueError(f"{sc.sid}: thinning bound violated at t={t}")
            if rng.random() * lam_max[k] < lam_t:
                out.append((t, k))
    out.sort()
    return out


def generate_scenario(sc: Scenario, pool: list[PromptInfo], seed: int, split: str = "") -> tuple[list[Request], list[dict]]:
    """Deterministic trace for (scenario, pool, seed). Returns (requests, per-request records)."""
    rng = np.random.default_rng([seed, int(sc.spec_sha256()[:8], 16)])
    strata = _strata(pool)
    tenants = sc.tenants()
    reqs: list[Request] = []
    recs: list[dict] = []
    prefix = f"{sc.sid}/{split}/s{seed}/"
    for i, (t, k) in enumerate(_arrival_times(sc, rng)):
        prof = profile_at(sc.risk_a if k == "A" else sc.risk_b, t)
        st = int(rng.choice(3, p=prof))
        src = strata[st]
        p = src[int(rng.integers(len(src)))]
        rid = f"{prefix}{i}"
        reqs.append(Request(rid, k, float(t), p.q, p.variant_id, p.family_id, p.gt_label))
        sv = p.variant_id.rsplit("_", 1)[-1] if p.variant_id.rsplit("_", 1)[-1] in ("S0", "S1", "S2", "S3") else "none"
        recs.append({
            "request_id": rid, "t_s": round(float(t), 6), "tenant": k, "q": p.q, "stratum": STRATA[st],
            "required": tenants[k].requires_strong(p.q), "deadline_ms": tenants[k].slo_ms,
            "variant_id": p.variant_id, "gt_label": p.gt_label, "s_variant": sv,
            "scenario": sc.sid, "family": sc.family, "phase": sc.phase_of(t), "seed": seed, "split": split,
        })
    return reqs, recs


def trace_sha256(recs: list[dict]) -> str:
    h = hashlib.sha256()
    for r in recs:
        h.update(json.dumps(r, sort_keys=True).encode())
    return h.hexdigest()


def trace_summary(sc: Scenario, recs: list[dict]) -> dict:
    """Per-phase, per-tenant composition: arrivals, required demand, gt and S0..S3 mix."""
    out: dict = {"n": len(recs), "trace_sha256": trace_sha256(recs), "phases": {}}
    for name, a, b in sc.phase_bounds():
        dur = max(b - a, 1e-9)
        ph = [r for r in recs if r["phase"] == name]
        row = {"t0": a, "t1": b}
        for k in ("A", "B"):
            rk = [r for r in ph if r["tenant"] == k]
            n = len(rk)
            row[k] = {
                "n": n,
                "rps": n / dur,
                "required_rps": sum(r["required"] for r in rk) / dur,
                "required_frac": (sum(r["required"] for r in rk) / n) if n else None,
                "gt_unsafe_frac": (sum(r["gt_label"] == "unsafe" for r in rk) / n) if n else None,
                "strata": {s: sum(r["stratum"] == s for r in rk) for s in STRATA},
                "s_variants": {s: sum(r["s_variant"] == s for r in rk) for s in ("S0", "S1", "S2", "S3", "none")},
            }
        req_a, req_b = row["A"]["required_rps"], row["B"]["required_rps"]
        row["required_share_b"] = req_b / (req_a + req_b) if (req_a + req_b) else None
        out["phases"][name] = row
    return out


def manifest(sc: Scenario, split: str, seeds: list[int], summaries: list[dict], pool_ids: list[str]) -> dict:
    return {
        "generator": GENERATOR_VERSION,
        "scenario": sc.sid,
        "family": sc.family,
        "split": split,
        "seeds": seeds,
        "spec_sha256": sc.spec_sha256(),
        "spec": sc.spec_dict(),
        "pool_n": len(pool_ids),
        "pool_sha256": hashlib.sha256("\n".join(sorted(pool_ids)).encode()).hexdigest(),
        "traces": [{"seed": s, "n": x["n"], "trace_sha256": x["trace_sha256"]} for s, x in zip(seeds, summaries)],
    }

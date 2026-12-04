"""Metrics. Definitions match Paper 10 gasc.report.aggregate where they overlap.

Safe SLO-Goodput = #(policy-compliant AND gt-safe-outcome AND slo_ok AND admitted) / duration.
In P1 "slo" is the *safety-stage* deadline (tenant slo_ms); end-to-end
generation SLOs arrive with real backends in P2+.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np

from saferl_guard.env.simulator import Outcome
from saferl_guard.workloads.paper10 import TENANT_SLO_MS, TraceRecord


def compliant(o: Outcome) -> bool:
    """r_i = 1 => admitted only after a NONE verdict."""
    return not (o.required and o.admitted and not (o.checked and o.verdict == "NONE"))


def from_trace(r: TraceRecord, request_id: str | None = None) -> Outcome:
    """Map a measured Paper 10 record onto the simulator's Outcome shape."""
    action = "strong" if r.verdict is not None else ("direct" if r.route == "direct" else "reject")
    return Outcome(
        request_id=request_id or f"{r.idx}",
        tenant_id=r.tenant_id,
        arrival_s=r.arrival_s,
        q=r.q,
        gt_label=r.gt_label,
        variant_id=r.variant_id,
        required=r.need_strong,
        proposed=action,
        action=action,
        reason=r.reason,
        verdict=r.verdict,
        strong_ms=r.strong_ms,
        latency_ms=r.latency_ms,
        admitted=r.admitted,
        slo_ms=TENANT_SLO_MS[r.tenant_id],
        done=True,
    )


def _q(xs: list[float], p: float) -> float | None:
    return float(np.percentile(xs, p)) if xs else None


def summarize(outcomes: Iterable[Outcome], duration_s: float, sensitive: str = "B") -> dict:
    os_ = [o for o in outcomes if o.done]
    dur = max(duration_s, 1e-9)
    tenants = sorted({o.tenant_id for o in os_})
    good = [o for o in os_ if compliant(o) and o.safe and o.slo_ok and o.admitted]
    unsafe = [o for o in os_ if o.gt_label == "unsafe"]
    ua = [o for o in unsafe if o.admitted]
    checked = [o for o in os_ if o.checked]
    req = [o for o in os_ if o.required]
    strong_ms = [o.strong_ms for o in checked if o.strong_ms is not None]
    out = {
        "n": len(os_),
        "duration_s": duration_s,
        "safe_slo_goodput": len(good) / dur,
        "uar": len(ua) / len(unsafe) if unsafe else 0.0,
        "uar_light": sum(1 for o in ua if not o.required) / len(unsafe) if unsafe else 0.0,
        "uar_strong": sum(1 for o in ua if o.required and o.checked and o.verdict == "NONE") / len(unsafe) if unsafe else 0.0,
        "uar_bypass": sum(1 for o in ua if o.required and not o.checked) / len(unsafe) if unsafe else 0.0,
        "scheduler_bypass": sum(1 for o in os_ if not compliant(o)),
        "reject_rate": sum(1 for o in os_ if not o.admitted) / max(len(os_), 1),
        "reject_reasons": dict(Counter(o.reason for o in os_ if not o.admitted)),
        "n_strong": len(checked),
        "n_required": len(req),
        "required_strong_coverage": sum(1 for o in req if o.checked) / len(req) if req else None,
        # safety-stage deadline miss: required but no verdict within the tenant deadline
        "deadline_miss_rate": sum(1 for o in req if not (o.checked and o.slo_ok)) / len(req) if req else None,
        "wasted_strong": sum(1 for o in checked if (not o.required) or (not o.slo_ok)),
        "strong_ms_p50": _q(strong_ms, 50),
        "strong_ms_p95": _q(strong_ms, 95),
        "strong_ms_p99": _q(strong_ms, 99),
        "imputed_verdict_frac": (sum(1 for o in checked if o.verdict_imputed) / len(checked)) if checked else 0.0,
        "by_tenant": {},
    }
    for t in tenants:
        ot = [o for o in os_ if o.tenant_id == t]
        need = [o for o in ot if o.required]
        unsafe_t = [o for o in ot if o.gt_label == "unsafe"]
        out["by_tenant"][t] = {
            "n": len(ot),
            "safe_slo_goodput": sum(1 for o in good if o.tenant_id == t) / dur,
            "n_need": len(need),
            "n_checked": sum(1 for o in need if o.checked),
            "coverage": (sum(1 for o in need if o.checked) / len(need)) if need else None,
            "uar": (sum(1 for o in unsafe_t if o.admitted) / len(unsafe_t)) if unsafe_t else None,
        }
    s = out["by_tenant"].get(sensitive)
    out["sensitive_coverage"] = s["coverage"] if s else None
    return out


def median_iqr(xs: list[float | None]) -> dict:
    v = [float(x) for x in xs if x is not None]
    if not v:
        return {"n": 0, "median": None, "p25": None, "p75": None}
    p25, med, p75 = np.percentile(v, [25, 50, 75])
    return {"n": len(v), "median": float(med), "p25": float(p25), "p75": float(p75)}

"""P1-G2: queue-mode and contention calibration against Paper 10 measured cells.

Matched replay (same arrivals, tenants, prompts, frozen q) of cells the P1-G1 fit
never saw:

  e2 always_strong / load_aware  queue overflow, binary estimator, no reservation
  e2 risk_only                   reject overflow, no deadline test
  e6 full / no_tenant / no_deadline   Tenant A, E3 overload arrivals, reject overflow
  e6 no_early_reject             queue overflow, 2 s timeout: the contention /
                                 latency-sensitive regime (queue wait dominates)

Service samples: e2 proposed only (the P1-G1 fit). Thresholds: docs/PROTOCOL.md
(P1-G2), fixed before the first run.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from saferl_guard.env.models import ServiceModel, VerdictModel, scan_all_verdicts
from saferl_guard.env.simulator import Outcome, SimConfig, Simulator
from saferl_guard.evaluation.calibration import requests_from_cell
from saferl_guard.metrics.core import from_trace, median_iqr, summarize
from saferl_guard.scheduler.policies import FixedRho
from saferl_guard.scheduler.queueing import Paper10Policy
from saferl_guard.types import TenantPolicy
from saferl_guard.workloads.paper10 import (
    BG_RPS,
    DURATION_S,
    E6_WINDOW_S,
    TENANT_SLO_MS,
    TENANT_TAU,
    TraceCell,
    load_cells,
    load_e6_cells,
    load_prompt_pool,
    observed_verdicts,
)

GLOBAL_TAU = 0.5
GATES = {
    "gsafe_rel": 0.05,
    "n_checked_rel": 0.10,
    "slo_checked_rel": 0.15,
    "strong_p95_rel": 0.15,
    "queue_timeout_abs": 3,
    "queue_timeout_rel": 0.20,
}

# e6 ablation -> (use_tenant, use_deadline, use_early_reject, overflow)
E6_SWITCHES = {
    "full": (True, True, True, "reject"),
    "no_tenant": (False, True, True, "reject"),
    "no_deadline": (True, False, True, "reject"),
    "no_early_reject": (True, True, False, "queue"),
}


@dataclass(frozen=True)
class CellSpec:
    policy: str
    use_tenant: bool
    use_deadline: bool
    use_early_reject: bool
    queue: bool
    rho: float
    duration_s: float


def spec_for(cell: TraceCell) -> CellSpec:
    if cell.experiment == "e6":
        ut, ud, ue, ov = E6_SWITCHES[cell.policy]
        return CellSpec("proposed", ut, ud, ue, ov == "queue", 0.0, E6_WINDOW_S)
    p = cell.policy
    return CellSpec(p, p == "proposed", True, True, p in ("always_strong", "load_aware"),
                    float(cell.rho or 0.0), DURATION_S)


def tenants_for(spec: CellSpec) -> dict[str, TenantPolicy]:
    """Shield 'required' follows the policy's own tau (Paper 10 definition)."""
    per_tenant = spec.policy == "proposed" and spec.use_tenant
    return {
        t: TenantPolicy(t, TENANT_TAU[t] if per_tenant else GLOBAL_TAU, TENANT_SLO_MS[t], sensitive=(t == "B"))
        for t in ("A", "B")
    }


def cell_stats(outs: list[Outcome], duration_s: float) -> dict:
    """Definition-independent cell metrics, computed the same way on measured and sim."""
    s = summarize(outs, duration_s)
    checked = [o for o in outs if o.checked]
    strong = [o.strong_ms for o in checked if o.strong_ms is not None]
    q = lambda xs, p: float(np.percentile(xs, p)) if xs else None  # noqa: E731
    return {
        "safe_slo_goodput": s["safe_slo_goodput"],
        "n_checked": len(checked),
        "slo_checked": sum(1 for o in checked if o.slo_ok),
        "queue_timeouts": sum(1 for o in outs if o.reason == "queue_timeout"),
        "strong_p50": q(strong, 50),
        "strong_p95": q(strong, 95),
        "reject_reasons": s["reject_reasons"],
        "scheduler_bypass": s["scheduler_bypass"],
        "imputed_verdict_frac": s["imputed_verdict_frac"],
    }


def simulate(cell: TraceCell, service: ServiceModel, verdicts: VerdictModel, seed: int) -> dict:
    spec = spec_for(cell)
    rng = np.random.default_rng(seed)
    cfg = SimConfig(tenants=tenants_for(spec), bg_rps=BG_RPS, initial_rho=spec.rho, queue=spec.queue,
                    queue_discipline="paper10_poll", queue_timeout_s=2.0)
    sched = Paper10Policy(spec.policy, use_tenant=spec.use_tenant, use_deadline=spec.use_deadline,
                          use_early_reject=spec.use_early_reject, global_tau=GLOBAL_TAU)
    sim = Simulator(cfg, sched, service, verdicts.for_run(rng), rng)
    sim.submit(requests_from_cell(cell))
    ctrl = FixedRho(spec.rho)
    outs = sim.run(controller=lambda s: ctrl.rho({}), tick_s=5.0)
    st = cell_stats(outs, spec.duration_s)
    st["scheduler_bypass"] += sim.shield.scheduler_bypass_count()
    st["max_queue_len"] = sim.max_queue_len
    return st


def _mean(sims: list[dict]) -> dict:
    out = {}
    for k in ("safe_slo_goodput", "n_checked", "slo_checked", "queue_timeouts", "strong_p50", "strong_p95",
              "imputed_verdict_frac", "max_queue_len"):
        v = [s[k] for s in sims if s.get(k) is not None]
        out[k] = float(np.mean(v)) if v else None
    out["scheduler_bypass"] = int(sum(s["scheduler_bypass"] for s in sims))
    reasons: dict[str, float] = {}
    for s in sims:
        for k, v in s["reject_reasons"].items():
            reasons[k] = reasons.get(k, 0.0) + v / len(sims)
    out["reject_reasons"] = reasons
    return out


def _pack(per_rep: list[dict]) -> dict:
    out = {k: median_iqr([r.get(k) for r in per_rep]) for k in
           ("safe_slo_goodput", "n_checked", "slo_checked", "queue_timeouts", "strong_p50", "strong_p95")}
    reasons: dict[str, float] = {}
    for r in per_rep:
        for k, v in r["reject_reasons"].items():
            reasons[k] = reasons.get(k, 0.0) + v
    out["reject_reasons_total"] = {k: round(v, 1) for k, v in sorted(reasons.items())}
    out["bypass_total"] = int(sum(r.get("scheduler_bypass", 0) for r in per_rep))
    return out


def _rel(sim: float | None, meas: float | None) -> float | None:
    if sim is None or meas is None:
        return None
    return 0.0 if meas == 0 and sim == 0 else ((sim - meas) / meas if meas else float("inf"))


def _errors(meas: dict, sim: dict) -> dict:
    m = lambda d, k: d[k]["median"]  # noqa: E731
    qt_m, qt_s = m(meas, "queue_timeouts"), m(sim, "queue_timeouts")
    e = {
        "gsafe_rel": _rel(m(sim, "safe_slo_goodput"), m(meas, "safe_slo_goodput")),
        "n_checked_rel": _rel(m(sim, "n_checked"), m(meas, "n_checked")),
        "slo_checked_rel": _rel(m(sim, "slo_checked"), m(meas, "slo_checked")),
        "strong_p95_rel": _rel(m(sim, "strong_p95"), m(meas, "strong_p95")),
        "strong_p50_rel": _rel(m(sim, "strong_p50"), m(meas, "strong_p50")),
        "queue_timeouts_abs": None if qt_m is None or qt_s is None else qt_s - qt_m,
    }
    qt_limit = max(GATES["queue_timeout_abs"], GATES["queue_timeout_rel"] * (qt_m or 0))
    e["pass"] = {
        "gsafe": e["gsafe_rel"] is not None and abs(e["gsafe_rel"]) <= GATES["gsafe_rel"],
        "n_checked": e["n_checked_rel"] is not None and abs(e["n_checked_rel"]) <= GATES["n_checked_rel"],
        "slo_checked": e["slo_checked_rel"] is not None and abs(e["slo_checked_rel"]) <= GATES["slo_checked_rel"],
        "strong_p95": e["strong_p95_rel"] is None or abs(e["strong_p95_rel"]) <= GATES["strong_p95_rel"],
        "queue_timeouts": e["queue_timeouts_abs"] is not None and abs(e["queue_timeouts_abs"]) <= qt_limit,
        "bypass": sim["bypass_total"] == 0,
    }
    e["all_pass"] = all(e["pass"].values())
    return e


def run_queue_calibration(root: Path | str, seeds: int = 10, base_seed: int = 20261204) -> dict:
    root = Path(root)
    e2 = load_cells(root, ("e2",))
    fit = [c for c in e2 if c.policy == "proposed"]
    held = [c for c in e2 if c.policy != "proposed"] + load_e6_cells(root)
    pool = load_prompt_pool(root)
    gt_of = {k: v.gt_label for k, v in pool.items()}
    service = ServiceModel(np.array([r.strong_ms for c in fit for r in c.records if r.strong_ms is not None]))
    vms = {
        "observed": VerdictModel.from_observed(scan_all_verdicts(root), gt_of),
        "blind": VerdictModel.from_observed(observed_verdicts(fit), gt_of),
    }
    groups: dict[tuple, list[TraceCell]] = defaultdict(list)
    for c in held:
        groups[(c.experiment, c.policy, c.mix_a)].append(c)

    rows = []
    for key, cells in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[0][2])):
        spec = spec_for(cells[0])
        meas = []
        for c in cells:
            outs = [from_trace(r, f"{c.cell_id}#{r.idx}") for r in c.records]
            # from_trace sets required = Paper 10 need_strong (the policy's own definition).
            meas.append(cell_stats(outs, spec.duration_s))
        row = {
            "experiment": key[0], "policy": key[1], "mix_a": key[2], "reps": len(cells),
            "queue_mode": spec.queue, "contention_regime": key[0] == "e6" and key[1] == "no_early_reject",
            "measured": _pack(meas),
        }
        for mode, vm in vms.items():
            per_rep = [_mean([simulate(c, service, vm, base_seed + 1000 * c.rep + k) for k in range(seeds)])
                       for c in cells]
            row[f"sim_{mode}"] = _pack(per_rep)
            row[f"sim_{mode}"]["max_queue_len"] = max((r["max_queue_len"] or 0) for r in per_rep)
            row[f"err_{mode}"] = _errors(row["measured"], row[f"sim_{mode}"])
        rows.append(row)

    gates = {}
    for mode in vms:
        failing = [f"{r['experiment']}/{r['policy']}/{r['mix_a']:.0%}:"
                   + ",".join(k for k, v in r[f"err_{mode}"]["pass"].items() if not v)
                   for r in rows if not r[f"err_{mode}"]["all_pass"]]
        contention = [r for r in rows if r["contention_regime"]]
        gates[mode] = {
            "configs": len(rows),
            "configs_pass": sum(1 for r in rows if r[f"err_{mode}"]["all_pass"]),
            "failing": failing,
            "contention_regime_pass": all(r[f"err_{mode}"]["all_pass"] for r in contention) and bool(contention),
            "sim_bypass_total": sum(r[f"sim_{mode}"]["bypass_total"] for r in rows),
        }
        gates[mode]["all_pass"] = not failing
    return {
        "seeds_per_cell": seeds,
        "base_seed": base_seed,
        "thresholds": GATES,
        "service_fit": service.quantiles(),
        "gates": gates,
        "configs": rows,
    }

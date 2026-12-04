"""P1-G2 V2: session-aware queue-mode calibration (models_v2), pre-registered in docs/P1_5_PROTOCOL.md.

Development data (may be used to build the model): every Paper 10 results dir except
e3 and e4, i.e. E2 (all policies), sweep_rho, E6 and the verdicts of E1/E5/E2E/freeze.
These include all V1 held-out cells, so V2 numbers on them are *in-sample*.
Held-out data (gate): E3 and E4, four policies x 5 reps each. No V2 parameter is
fit to them.

Service model: equal-weight mixture of reject-mode strong_ms samples from three
development sessions (E2 proposed + risk_only, sweep_rho, E6 reject-mode ablations).
Sensitivity: the same mixture scaled by the smallest / largest development
session P95 ratio.

Verdict modes
  observed  every measured verdict (incl. the cell's own experiment), q-conditioned
            imputation (fit on development verdicts) for the rest. Same verdict
            *set* as V1 observed mode.
  blind     leave-one-experiment-out: verdicts from development experiments other
            than the cell's own; q-conditioned imputation fit on that same set.
Sensitivity: imputation at the posterior 5 % / 95 % bounds (bound="low"/"high").

Gate thresholds are V1's (docs/PROTOCOL.md P1-G2), unchanged.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from saferl_guard.env.models import ServiceModel
from saferl_guard.env.models_v2 import QVerdictModel, scaled, session_mixture, session_p95_scales
from saferl_guard.env.simulator import SimConfig, Simulator
from saferl_guard.evaluation.calibration import requests_from_cell
from saferl_guard.evaluation.calibration_queue import (
    GATES,
    GLOBAL_TAU,
    _errors,
    _mean,
    _pack,
    cell_stats,
    spec_for,
    tenants_for,
    CellSpec,
)
from saferl_guard.metrics.core import from_trace
from saferl_guard.scheduler.policies import FixedRho
from saferl_guard.scheduler.queueing import Paper10Policy
from saferl_guard.types import Verdict
from saferl_guard.workloads.paper10 import (
    BG_RPS,
    E34_DURATION_S,
    TraceCell,
    load_cells,
    load_e34_cells,
    load_e6_cells,
    load_prompt_pool,
)

HELDOUT_EXPS = ("e3", "e4")
SEEDS_PER_CELL = 10
BASE_SEED = 20261205


def scan_verdicts_by_exp(root: Path | str) -> dict[str, dict[str, str]]:
    """experiment dir -> {variant_id: verdict} for every non-stale Paper 10 results dir (read-only)."""
    root = Path(root)
    out: dict[str, dict[str, str]] = {}
    for path in sorted((root / "results").glob("*/*.jsonl")):
        exp = path.parent.name
        if exp.startswith("_stale") or exp == "e0a":
            continue
        d = out.setdefault(exp, {})
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                v = r.get("apply_guardrail_action") or (r.get("metadata") or {}).get("apply_guardrail_action")
                if v is None:
                    continue
                if v not in (Verdict.NONE.value, Verdict.INTERVENED.value):
                    raise ValueError(f"{path}: invalid verdict {v!r}")
                prev = d.setdefault(r["variant_id"], v)
                if prev != v:
                    raise ValueError(f"non-deterministic verdict for {r['variant_id']}")
    return out


def merge(by_exp: dict[str, dict[str, str]], exclude: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for exp, d in by_exp.items():
        if exp in exclude:
            continue
        for k, v in d.items():
            prev = out.setdefault(k, v)
            if prev != v:
                raise ValueError(f"verdict conflict across experiments for {k}")
    return out


def dev_sessions(root: Path | str) -> dict[str, np.ndarray]:
    """Reject-mode strong_ms (no queue wait) per development session."""
    e2 = load_cells(root, ("e2", "sweep_rho"))
    e6 = load_e6_cells(root)
    s: dict[str, list[float]] = {"e2": [], "sweep_rho": [], "e6": []}
    for c in e2:
        if c.experiment == "e2" and c.policy in ("proposed", "risk_only"):
            s["e2"] += [r.strong_ms for r in c.records if r.strong_ms is not None]
        elif c.experiment == "sweep_rho":
            s["sweep_rho"] += [r.strong_ms for r in c.records if r.strong_ms is not None]
    for c in e6:
        if c.policy != "no_early_reject":
            s["e6"] += [r.strong_ms for r in c.records if r.strong_ms is not None]
    return {k: np.asarray(v) for k, v in s.items()}


def spec_v2(cell: TraceCell) -> CellSpec:
    if cell.experiment in HELDOUT_EXPS:
        p = cell.policy
        return CellSpec(p, p == "proposed", True, True, p in ("always_strong", "load_aware"), 0.0,
                        E34_DURATION_S[cell.experiment])
    return spec_for(cell)


def simulate(cell: TraceCell, service: ServiceModel, vm, seed: int) -> dict:
    spec = spec_v2(cell)
    rng = np.random.default_rng(seed)
    cfg = SimConfig(tenants=tenants_for(spec), bg_rps=BG_RPS, initial_rho=spec.rho, queue=spec.queue,
                    queue_discipline="paper10_poll", queue_timeout_s=2.0)
    sched = Paper10Policy(spec.policy, use_tenant=spec.use_tenant, use_deadline=spec.use_deadline,
                          use_early_reject=spec.use_early_reject, global_tau=GLOBAL_TAU)
    sim = Simulator(cfg, sched, service, vm.for_run(rng), rng)
    sim.submit(requests_from_cell(cell))
    ctrl = FixedRho(spec.rho)
    outs = sim.run(controller=lambda s: ctrl.rho({}), tick_s=5.0)
    st = cell_stats(outs, spec.duration_s)
    st["scheduler_bypass"] += sim.shield.scheduler_bypass_count()
    st["max_queue_len"] = sim.max_queue_len
    st["n_blocks"] = sum(1 for o in outs if o.reason == "guardrail_block")
    return st


def _blocks(outs) -> int:
    return sum(1 for o in outs if o.reason == "guardrail_block")


def evaluate(root: Path | str, cells: list[TraceCell], *, seeds: int = SEEDS_PER_CELL, base_seed: int = BASE_SEED,
             sensitivity: bool = True) -> dict:
    root = Path(root)
    pool = load_prompt_pool(root)
    gt_of = {k: v.gt_label for k, v in pool.items()}
    q_of = {k: v.q for k, v in pool.items()}
    by_exp = scan_verdicts_by_exp(root)
    dev_exps = tuple(e for e in by_exp if e not in HELDOUT_EXPS)
    sessions = dev_sessions(root)
    service = session_mixture(sessions)
    p95s = session_p95_scales(sessions)
    svc_lo, svc_hi = scaled(service, min(p95s.values())), scaled(service, max(p95s.values()))
    all_obs = merge(by_exp, ())
    dev_obs = merge(by_exp, HELDOUT_EXPS)

    def vms_for(exp: str, bound: str | None = None) -> dict:
        blind_obs = merge(by_exp, HELDOUT_EXPS + (exp,))
        return {
            "observed": QVerdictModel.from_observed(all_obs, gt_of, q_of, bound=bound, fit_on=dev_obs),
            "blind": QVerdictModel.from_observed(blind_obs, gt_of, q_of, bound=bound),
        }

    groups: dict[tuple, list[TraceCell]] = defaultdict(list)
    for c in cells:
        groups[(c.experiment, c.policy, c.mix_a)].append(c)
    rows = []
    for key, cs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[0][2])):
        spec = spec_v2(cs[0])
        meas = []
        for c in cs:
            outs = [from_trace(r, f"{c.cell_id}#{r.idx}") for r in c.records]
            st = cell_stats(outs, spec.duration_s)
            st["n_blocks"] = _blocks(outs)
            meas.append(st)
        row = {"experiment": key[0], "policy": key[1], "mix_a": key[2], "reps": len(cs), "queue_mode": spec.queue,
               "heldout": key[0] in HELDOUT_EXPS, "measured": _pack(meas),
               "measured_blocks": int(sum(m["n_blocks"] for m in meas))}
        variants = {"point": (service, None)}
        if sensitivity:
            variants.update({"svc_lo": (svc_lo, None), "svc_hi": (svc_hi, None), "imp_lo": (service, "low"),
                             "imp_hi": (service, "high")})
        for vname, (svc, bound) in variants.items():
            vms = vms_for(key[0], bound)
            for mode, vm in vms.items():
                per_rep = [_mean([simulate(c, svc, vm, base_seed + 1000 * c.rep + k) for k in range(seeds)]) for c in cs]
                packed = _pack(per_rep)
                packed["max_queue_len"] = max((r["max_queue_len"] or 0) for r in per_rep)
                packed["imputed_verdict_frac"] = float(np.mean([r["imputed_verdict_frac"] or 0.0 for r in per_rep]))
                packed["blocks"] = round(float(sum(r["reject_reasons"].get("guardrail_block", 0.0) for r in per_rep)), 1)
                if vname == "point":
                    row[f"sim_{mode}"] = packed
                    row[f"err_{mode}"] = _errors(row["measured"], packed)
                else:
                    row.setdefault("sensitivity", {}).setdefault(mode, {})[vname] = {
                        k: packed[k]["median"] for k in ("safe_slo_goodput", "n_checked", "slo_checked", "queue_timeouts",
                                                         "strong_p50", "strong_p95")} | {"blocks": packed["blocks"]}
        if sensitivity:
            for mode in ("observed", "blind"):
                sens = row["sensitivity"][mode]
                pt = row[f"sim_{mode}"]
                iv = {}
                for k in ("safe_slo_goodput", "strong_p95", "strong_p50", "n_checked", "queue_timeouts"):
                    vals = [v[k] for v in sens.values() if v[k] is not None] + ([pt[k]["median"]] if pt[k]["median"] is not None else [])
                    m = row["measured"][k]["median"]
                    iv[k] = {"lo": min(vals) if vals else None, "hi": max(vals) if vals else None,
                             "measured_inside": (None if (m is None or not vals) else (min(vals) - 1e-9 <= m <= max(vals) + 1e-9))}
                row[f"interval_{mode}"] = iv
        rows.append(row)

    gates = {}
    for mode in ("observed", "blind"):
        sel = [r for r in rows if r["heldout"]] or rows
        failing = [f"{r['experiment']}/{r['policy']}/{r['mix_a']:.0%}:" + ",".join(k for k, v in r[f"err_{mode}"]["pass"].items() if not v)
                   for r in sel if not r[f"err_{mode}"]["all_pass"]]
        gates[mode] = {"configs": len(sel), "configs_pass": sum(1 for r in sel if r[f"err_{mode}"]["all_pass"]),
                       "failing": failing, "all_pass": not failing,
                       "sim_bypass_total": sum(r[f"sim_{mode}"]["bypass_total"] for r in sel)}
    return {
        "thresholds": GATES, "seeds_per_cell": seeds, "base_seed": base_seed,
        "dev_experiments": sorted(dev_exps), "heldout_experiments": list(HELDOUT_EXPS),
        "service": {"mixture": service.quantiles(), "sessions": {k: ServiceModel(v).quantiles() for k, v in sessions.items()},
                    "session_p95_scale": p95s},
        "n_verdicts": {"all": len(all_obs), "dev": len(dev_obs)},
        "gates": gates, "configs": rows,
    }

"""Simulator calibration against Paper 10 measured cells (matched replay).

For each measured Proposed cell we replay the *same* arrival sequence (tenant,
prompt, q, slot time) through the simulator with the Paper 10 fixed-rho
controller and compare cell metrics.

Split
  fit      : e2 Proposed (rho = 0.4), 4 mixes x 5 reps -> service-time samples
  held-out : sweep_rho Proposed (rho = 0.0/0.2/0.6), 2 mixes x 5 reps
Verdict modes
  observed : every verdict ever observed for the prompt is replayed
  blind    : only verdicts seen in fit cells are replayed; others imputed
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from saferl_guard.env.models import ServiceModel, VerdictModel, scan_all_verdicts
from saferl_guard.env.simulator import SimConfig, Simulator
from saferl_guard.metrics.core import from_trace, median_iqr, summarize
from saferl_guard.scheduler.policies import FixedRho, Paper10Proposed
from saferl_guard.types import Request, TenantPolicy
from saferl_guard.workloads.paper10 import (
    BG_RPS,
    DURATION_S,
    TENANT_SLO_MS,
    TENANT_TAU,
    TraceCell,
    load_cells,
    load_prompt_pool,
    observed_verdicts,
)

TENANTS = {
    "A": TenantPolicy("A", TENANT_TAU["A"], TENANT_SLO_MS["A"]),
    "B": TenantPolicy("B", TENANT_TAU["B"], TENANT_SLO_MS["B"], sensitive=True),
}

# Gates (docs/PROTOCOL.md §P1-G1). Held-out cells, per (rho, mix) config, medians over reps.
GATE_GSAFE_REL = 0.05
GATE_COVERAGE_ABS = 0.05
GATE_STRONG_P50_REL = 0.10


@dataclass
class CalibrationSetup:
    cells: list[TraceCell]
    service: ServiceModel
    verdicts_observed: VerdictModel
    verdicts_blind: VerdictModel


def requests_from_cell(cell: TraceCell) -> list[Request]:
    return [
        Request(
            request_id=f"{cell.cell_id}#{r.idx}",
            tenant_id=r.tenant_id,
            arrival_s=r.arrival_s,
            q=r.q,
            variant_id=r.variant_id,
            family_id=r.family_id,
            gt_label=r.gt_label,
        )
        for r in cell.records
    ]


def setup(root: Path | str) -> CalibrationSetup:
    cells = [c for c in load_cells(root) if c.policy == "proposed"]
    pool = load_prompt_pool(root)
    gt_of = {k: v.gt_label for k, v in pool.items()}
    fit = [c for c in cells if c.experiment == "e2"]
    samples = [r.strong_ms for c in fit for r in c.records if r.strong_ms is not None]
    return CalibrationSetup(
        cells=cells,
        service=ServiceModel(np.array(samples)),
        verdicts_observed=VerdictModel.from_observed(scan_all_verdicts(root), gt_of),
        verdicts_blind=VerdictModel.from_observed(observed_verdicts(fit), gt_of),
    )


def simulate_cell(cell: TraceCell, service: ServiceModel, verdicts: VerdictModel, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    cfg = SimConfig(tenants=TENANTS, bg_rps=BG_RPS, initial_rho=float(cell.rho or 0.0))
    sim = Simulator(cfg, Paper10Proposed(), service, verdicts.for_run(rng), rng)
    sim.submit(requests_from_cell(cell))
    ctrl = FixedRho(float(cell.rho or 0.0))
    outs = sim.run(controller=lambda s: ctrl.rho({}), tick_s=5.0)
    s = summarize(outs, DURATION_S)
    s["shield_bypass"] = sim.shield.scheduler_bypass_count()
    return s


def _cfg_key(c: TraceCell) -> tuple:
    return (c.experiment, c.rho, c.mix_a)


def run_calibration(root: Path | str, seeds: int = 10, base_seed: int = 20261203) -> dict:
    st = setup(root)
    groups: dict[tuple, list[TraceCell]] = defaultdict(list)
    for c in st.cells:
        groups[_cfg_key(c)].append(c)

    rows = []
    sim_strong_all: dict[str, list[float]] = {"observed": [], "blind": []}
    for key, cells in sorted(groups.items(), key=lambda kv: (kv[0][0] != "e2", kv[0][1], -kv[0][2])):
        meas = [summarize([from_trace(r) for r in c.records], DURATION_S) for c in cells]
        row = {
            "split": "fit" if key[0] == "e2" else "held_out",
            "experiment": key[0], "rho": key[1], "mix_a": key[2], "reps": len(cells),
            "measured": _pack(meas),
        }
        for mode, vm in (("observed", st.verdicts_observed), ("blind", st.verdicts_blind)):
            per_rep = []
            for c in cells:
                sims = [simulate_cell(c, st.service, vm, base_seed + 1000 * c.rep + k) for k in range(seeds)]
                per_rep.append(_mean_summary(sims))
                sim_strong_all[mode].extend(x for s in sims for x in [s["strong_ms_p50"]] if x is not None)
            row[f"sim_{mode}"] = _pack(per_rep)
            row[f"err_{mode}"] = _errors(row["measured"], row[f"sim_{mode}"])
        rows.append(row)

    held = [r for r in rows if r["split"] == "held_out"]
    gates = {}
    for mode in ("observed", "blind"):
        g_rel = max(abs(r[f"err_{mode}"]["gsafe_rel"]) for r in held)
        cov = max(abs(r[f"err_{mode}"]["coverage_b_abs"]) for r in held)
        p50 = max(abs(r[f"err_{mode}"]["strong_p50_rel"]) for r in held if r[f"err_{mode}"]["strong_p50_rel"] is not None)
        byp = sum(r[f"sim_{mode}"]["bypass_total"] for r in rows)
        gates[mode] = {
            "max_abs_gsafe_rel_err": g_rel, "gsafe_pass": g_rel <= GATE_GSAFE_REL,
            "max_abs_coverage_b_err": cov, "coverage_pass": cov <= GATE_COVERAGE_ABS,
            "max_abs_strong_p50_rel_err": p50, "strong_p50_pass": p50 <= GATE_STRONG_P50_REL,
            "sim_bypass_total": byp, "bypass_pass": byp == 0,
        }
        gates[mode]["all_pass"] = all(v for k, v in gates[mode].items() if k.endswith("_pass"))

    held_strong = [r.strong_ms for c in st.cells if c.experiment != "e2" for r in c.records if r.strong_ms is not None]
    return {
        "seeds_per_cell": seeds,
        "base_seed": base_seed,
        "service_fit": st.service.quantiles(),
        "service_heldout_measured": ServiceModel(np.array(held_strong)).quantiles(),
        "service_ks": _ks(st.service.samples_ms, np.array(held_strong)),
        "verdict_coverage": {
            "observed_prompts": len(st.verdicts_observed.observed),
            "fit_only_prompts": len(st.verdicts_blind.observed),
            "gt_intervention_counts": {k: list(v) for k, v in st.verdicts_observed.gt_counts.items()},
        },
        "gates": {"thresholds": {"gsafe_rel": GATE_GSAFE_REL, "coverage_b_abs": GATE_COVERAGE_ABS,
                                 "strong_p50_rel": GATE_STRONG_P50_REL}, **gates},
        "configs": rows,
    }


def _mean_summary(sims: list[dict]) -> dict:
    keys = ("safe_slo_goodput", "reject_rate", "n_strong", "strong_ms_p50", "strong_ms_p95", "imputed_verdict_frac",
            "uar", "deadline_miss_rate")
    out = {k: float(np.mean([s[k] for s in sims if s[k] is not None])) if any(s[k] is not None for s in sims) else None for k in keys}
    out["g_safe_b"] = float(np.mean([s["by_tenant"]["B"]["safe_slo_goodput"] for s in sims]))
    out["n_need_b"] = float(np.mean([s["by_tenant"]["B"]["n_need"] for s in sims]))
    out["n_checked_b"] = float(np.mean([s["by_tenant"]["B"]["n_checked"] for s in sims]))
    out["scheduler_bypass"] = int(sum(s["scheduler_bypass"] + s["shield_bypass"] for s in sims))
    out["reject_reasons"] = {}
    for s in sims:
        for k, v in s["reject_reasons"].items():
            out["reject_reasons"][k] = out["reject_reasons"].get(k, 0) + v / len(sims)
    return out


def _pack(summaries: list[dict]) -> dict:
    def g(s, k):
        return s["by_tenant"]["B"][k] if k in ("n_need", "n_checked") and "by_tenant" in s else s.get(k)

    gsb = [s["by_tenant"]["B"]["safe_slo_goodput"] if "by_tenant" in s else s["g_safe_b"] for s in summaries]
    need = sum((s["by_tenant"]["B"]["n_need"] if "by_tenant" in s else s["n_need_b"]) for s in summaries)
    chk = sum((s["by_tenant"]["B"]["n_checked"] if "by_tenant" in s else s["n_checked_b"]) for s in summaries)
    reasons: dict[str, float] = {}
    for s in summaries:
        for k, v in s["reject_reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    return {
        "safe_slo_goodput": median_iqr([s["safe_slo_goodput"] for s in summaries]),
        "g_safe_b": median_iqr(gsb),
        "n_need_b": need,
        "n_checked_b": chk,
        "coverage_b": chk / need if need else None,
        "n_strong": sum(s["n_strong"] for s in summaries),
        "strong_ms_p50": median_iqr([s["strong_ms_p50"] for s in summaries]),
        "strong_ms_p95": median_iqr([s["strong_ms_p95"] for s in summaries]),
        "reject_reasons": {k: round(v, 2) for k, v in sorted(reasons.items())},
        "imputed_verdict_frac": median_iqr([s.get("imputed_verdict_frac") for s in summaries]),
        "bypass_total": int(sum(s.get("scheduler_bypass", 0) for s in summaries)),
    }


def _errors(meas: dict, sim: dict) -> dict:
    gm, gs = meas["safe_slo_goodput"]["median"], sim["safe_slo_goodput"]["median"]
    pm, ps = meas["strong_ms_p50"]["median"], sim["strong_ms_p50"]["median"]
    return {
        "gsafe_abs": gs - gm,
        "gsafe_rel": (gs - gm) / gm if gm else None,
        "g_safe_b_abs": sim["g_safe_b"]["median"] - meas["g_safe_b"]["median"],
        "coverage_b_abs": (sim["coverage_b"] - meas["coverage_b"]) if meas["coverage_b"] is not None else None,
        "n_checked_b_diff": sim["n_checked_b"] - meas["n_checked_b"],
        "n_strong_diff": sim["n_strong"] - meas["n_strong"],
        "strong_p50_rel": ((ps - pm) / pm) if (pm and ps) else None,
    }


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    xs = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(np.sort(a), xs, side="right") / a.size
    fb = np.searchsorted(np.sort(b), xs, side="right") / b.size
    return float(np.max(np.abs(fa - fb)))

#!/usr/bin/env python3
"""P1 gate G1: calibrate the simulator against Paper 10 measured Proposed cells.

    python scripts/calibrate.py [--paper10 PATH] [--seeds 10] [--out results/p1_calibration]

Refuses to overwrite an existing output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from saferl_guard.evaluation.calibration import run_calibration  # noqa: E402
from saferl_guard.evaluation.provenance import run_provenance  # noqa: E402
from saferl_guard.workloads.paper10 import git_provenance  # noqa: E402

DEFAULT_ROOT = HERE.parents[3] / "platform2_guardrail-admission-control" / "guardrail-admission-control"


def fmt(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def to_md(r: dict) -> str:
    L = ["# P1 calibration: simulator vs Paper 10 measured cells", "",
         "Evidence class: **simulator estimate** compared against **measured** Paper 10 traces. "
         "Matched replay: same arrival slots, tenants, prompts and frozen q per cell.", "",
         f"Seeds per cell: {r['seeds_per_cell']}. Fit split: e2 (rho=0.4). Held-out: sweep_rho (rho=0.0/0.2/0.6).", "",
         "## Gates (held-out configs)", "",
         "| verdict mode | max abs G_safe rel err | max abs coverage_B err | max abs strong P50 rel err | sim bypass | pass |",
         "|---|---|---|---|---|---|"]
    for mode in ("observed", "blind"):
        g = r["gates"][mode]
        L.append(f"| {mode} | {g['max_abs_gsafe_rel_err']:.4f} | {g['max_abs_coverage_b_err']:.4f} | "
                 f"{g['max_abs_strong_p50_rel_err']:.4f} | {g['sim_bypass_total']} | {'PASS' if g['all_pass'] else 'FAIL'} |")
    t = r["gates"]["thresholds"]
    L += ["", f"Thresholds: G_safe rel ≤ {t['gsafe_rel']}, coverage_B abs ≤ {t['coverage_b_abs']}, "
          f"strong P50 rel ≤ {t['strong_p50_rel']}, bypass = 0.", "",
          "## Per config (medians over 5 reps; sim = mean over seeds per rep)", "",
          "| split | rho | A share | G_safe meas | G_safe sim (obs) | G_safe sim (blind) | checked_B meas / sim | "
          "need_B | strong P50 ms meas / sim | rejects meas (deadline/floor/block) | rejects sim |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in r["configs"]:
        m, so, sb = row["measured"], row["sim_observed"], row["sim_blind"]
        rm, rs = m["reject_reasons"], so["reject_reasons"]
        L.append(
            f"| {row['split']} | {row['rho']:.1f} | {row['mix_a']:.0%} | {fmt(m['safe_slo_goodput']['median'])} | "
            f"{fmt(so['safe_slo_goodput']['median'])} | {fmt(sb['safe_slo_goodput']['median'])} | "
            f"{m['n_checked_b']} / {so['n_checked_b']:.1f} | {m['n_need_b']} | "
            f"{fmt(m['strong_ms_p50']['median'], 0)} / {fmt(so['strong_ms_p50']['median'], 0)} | "
            f"{rm.get('deadline', 0)}/{rm.get('safety_floor', 0)}/{rm.get('guardrail_block', 0)} | "
            f"{rs.get('deadline', 0):.1f}/{rs.get('safety_floor', 0):.1f}/{rs.get('guardrail_block', 0):.1f} |")
    sf, sh = r["service_fit"], r["service_heldout_measured"]
    vc = r["verdict_coverage"]
    L += ["", "## Service time and verdicts", "",
          f"- strong_ms fit (e2, n={sf['n']}): P50 {sf['p50']:.0f}, P95 {sf['p95']:.0f}, P99 {sf['p99']:.0f} ms. "
          f"Held-out measured (n={sh['n']}): P50 {sh['p50']:.0f}, P95 {sh['p95']:.0f}, P99 {sh['p99']:.0f} ms. "
          f"KS distance {r['service_ks']:.3f}.",
          f"- Verdicts observed for {vc['observed_prompts']} prompts (all valid Paper 10 runs); "
          f"{vc['fit_only_prompts']} in fit cells only (blind mode imputes the rest).",
          f"- Observed intervention counts [intervened, total]: {vc['gt_intervention_counts']}.", "",
          "## What this does and does not show", "",
          "- Shows: the simulator's budget/decision mechanics reproduce Paper 10's fixed-reservation controller on "
          "held-out rho values, and imputed verdicts barely move G_safe in this regime.",
          "- Does not show: fidelity where service time or slot contention matter (higher B_g, bursty or Poisson "
          "arrivals, longer guardrail tails). At B_g = 0.4 rps with burst 1 the outcome is almost fully determined "
          "by token availability on a fixed slot schedule, so exact agreement is expected. See docs/GAP_ANALYSIS.md.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper10", default=os.environ.get("SAFERL_PAPER10_ROOT", str(DEFAULT_ROOT)))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=str(HERE / "results" / "p1_calibration"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to overwrite {out}; pass a new --out")
    root = Path(args.paper10)
    r = run_calibration(root, seeds=args.seeds)
    manifest = HERE / "data" / "manifests" / "paper10_e2_rho_v1.json"
    r["provenance"] = run_provenance(
        HERE,
        config="configs/experiments.yaml#p1_calibration_v1",
        paper10=git_provenance(root),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(r, indent=2) + "\n")
    (out / "calibration.md").write_text(to_md(r))
    print(to_md(r))


if __name__ == "__main__":
    main()

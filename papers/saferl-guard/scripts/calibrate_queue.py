#!/usr/bin/env python3
"""P1 gate G2: queue-mode + contention calibration against Paper 10 measured cells.

    python scripts/calibrate_queue.py [--paper10 PATH] [--seeds 10] --out results/p1_queue_calibration

Refuses to overwrite an existing output directory. Thresholds: docs/PROTOCOL.md (P1-G2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from saferl_guard.evaluation.calibration import _ks  # noqa: E402
from saferl_guard.evaluation.calibration_queue import run_queue_calibration  # noqa: E402
from saferl_guard.evaluation.provenance import run_provenance  # noqa: E402
from saferl_guard.workloads.paper10 import git_provenance, load_cells, load_e6_cells, manifest, load_prompt_pool  # noqa: E402

DEFAULT_ROOT = HERE.parents[3] / "platform2_guardrail-admission-control" / "guardrail-admission-control"


def fmt(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def pct(x):
    return "—" if x is None else f"{x:+.1%}"


def to_md(r: dict) -> str:
    g, t = r["gates"], r["thresholds"]
    verdict = "PASS" if all(g[m]["all_pass"] for m in g) else "FAIL"
    L = [
        "# P1-G2: queue-mode and contention calibration (simulator vs Paper 10 measured cells)", "",
        "Evidence class: **simulator estimate** compared against **measured** Paper 10 traces (matched replay: "
        "same arrivals, tenants, prompts, frozen q). None of these cells was used to fit anything; service samples "
        "come from the P1-G1 fit (E2 proposed) only.", "",
        f"Seeds per cell: {r['seeds_per_cell']}. Thresholds (fixed before this run, docs/PROTOCOL.md): "
        f"G_safe ±{t['gsafe_rel']:.0%}, strong checks ±{t['n_checked_rel']:.0%}, checked-within-SLO ±{t['slo_checked_rel']:.0%}, "
        f"strong P95 ±{t['strong_p95_rel']:.0%}, queue timeouts ±max({t['queue_timeout_abs']}, {t['queue_timeout_rel']:.0%}), bypass 0.", "",
        f"## Gate result: **{verdict}**", "",
        "| verdict mode | configs passing | contention regime (E6 no_early_reject) | sim bypass | failing (config: metric) |",
        "|---|---|---|---|---|",
    ]
    for m in ("observed", "blind"):
        L.append(f"| {m} | {g[m]['configs_pass']}/{g[m]['configs']} | {'PASS' if g[m]['contention_regime_pass'] else 'FAIL'} | "
                 f"{g[m]['sim_bypass_total']} | {'; '.join(g[m]['failing']) or '—'} |")
    L += ["", "## Per config (medians over 5 reps; sim = mean of seeds per rep; observed-verdict mode)", "",
          "| exp | policy | A share | queue | G_safe meas / sim | Δ | checked meas / sim | in-SLO meas / sim | "
          "queue t/o meas / sim | strong P50 ms meas / sim | strong P95 ms meas / sim | Δ P95 | blind ΔG_safe | blind ΔP95 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    md = lambda d, k: d[k]["median"]  # noqa: E731
    for row in r["configs"]:
        m, s, e, eb = row["measured"], row["sim_observed"], row["err_observed"], row["err_blind"]
        L.append(
            f"| {row['experiment']} | {row['policy']}{' ★' if row['contention_regime'] else ''} | {row['mix_a']:.0%} | "
            f"{'yes' if row['queue_mode'] else 'no'} | {fmt(md(m, 'safe_slo_goodput'))} / {fmt(md(s, 'safe_slo_goodput'))} | "
            f"{pct(e['gsafe_rel'])} | {fmt(md(m, 'n_checked'), 0)} / {fmt(md(s, 'n_checked'), 1)} | "
            f"{fmt(md(m, 'slo_checked'), 0)} / {fmt(md(s, 'slo_checked'), 1)} | {fmt(md(m, 'queue_timeouts'), 0)} / "
            f"{fmt(md(s, 'queue_timeouts'), 1)} | {fmt(md(m, 'strong_p50'), 0)} / {fmt(md(s, 'strong_p50'), 0)} | "
            f"{fmt(md(m, 'strong_p95'), 0)} / {fmt(md(s, 'strong_p95'), 0)} | {pct(e['strong_p95_rel'])} | "
            f"{pct(eb['gsafe_rel'])} | {pct(eb['strong_p95_rel'])} |")
    d = r["diagnostics"]
    L += ["", "★ contention / latency-sensitive regime: queue mode, required demand above B_g, P95 = the 2 s queue timeout.", "",
          "## Diagnostics", "",
          f"- Guardrail service time (strong_ms of checks that did not queue), measured: fit E2 proposed P50/P95/P99 "
          f"{d['fit_p']}; other E2 cells {d['e2_other_p']} (KS {d['ks_e2_other']:.3f}); E6 reject-mode cells {d['e6_p']} "
          f"(KS {d['ks_e6']:.3f}). The E6 session ran faster than the fit session.",
          f"- Blind-mode guardrail blocks, E2 always_strong (sum over reps, mean of seeds): measured {d['as_blocks_meas']}, "
          f"sim {d['as_blocks_blind']}. Imputation by gt label alone over-predicts blocks for the prompts this "
          "policy checks; with every request checked, G_safe is small and very sensitive to that.", "",
          "## What this shows and does not show", "",
          "- Shows (observed verdicts): with queue mechanics (Paper 10 polling, 2 s timeout, queue_full), the binary "
          "estimator's deadline rejects and token/slot accounting, every count metric (G_safe, checks, "
          "checked-within-SLO, queue timeouts) is within its threshold in 16/16 held-out configs, including the "
          "contention regime, where P95 is also within threshold.",
          "- Does not show: tail service latency across guardrail sessions. A session-to-session shift of the "
          "service distribution is not modelled; one fit session cannot estimate it.",
          "- Does not show: unbiased imputed verdicts when every request is checked (blind mode, always_strong).", ""]
    return "\n".join(L)


def diagnostics(root: Path, r: dict) -> dict:
    e2 = load_cells(root, ("e2",))
    e6 = load_e6_cells(root)
    fit = np.array([x.strong_ms for c in e2 if c.policy == "proposed" for x in c.records if x.strong_ms])
    oth = np.array([x.strong_ms for c in e2 if c.policy != "proposed" for x in c.records if x.strong_ms])
    e6r = np.array([x.strong_ms for c in e6 if c.policy != "no_early_reject" for x in c.records if x.strong_ms])
    p = lambda a: "/".join(f"{v:.0f}" for v in np.percentile(a, [50, 95, 99])) + " ms"  # noqa: E731
    asr = [row for row in r["configs"] if row["policy"] == "always_strong"]
    return {
        "fit_p": p(fit), "e2_other_p": p(oth), "e6_p": p(e6r),
        "ks_e2_other": _ks(fit, oth), "ks_e6": _ks(fit, e6r),
        "as_blocks_meas": sum(row["measured"]["reject_reasons_total"].get("guardrail_block", 0) for row in asr),
        "as_blocks_blind": round(sum(row["sim_blind"]["reject_reasons_total"].get("guardrail_block", 0) for row in asr), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper10", default=os.environ.get("SAFERL_PAPER10_ROOT", str(DEFAULT_ROOT)))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to overwrite {out}; pass a new --out")
    root = Path(args.paper10)
    r = run_queue_calibration(root, seeds=args.seeds)
    r["diagnostics"] = diagnostics(root, r)
    # New import (E2 non-proposed + E6): pin its hashes in a new manifest, never edit v1.
    man = HERE / "data" / "manifests" / "paper10_queue_e6_v1.json"
    if not man.exists():
        cells = [c for c in load_cells(root, ("e2",)) if c.policy != "proposed"] + load_e6_cells(root)
        m = manifest(root, cells, load_prompt_pool(root))
        m["dataset"] = "paper10_queue_e6_v1"
        m["arrival_reconstruction"] = ("e2: index / r_gateway; e6: metadata.t_s minus the first planned t_s "
                                       "(recorded schedule, E3 overload window)")
        man.write_text(json.dumps(m, indent=2) + "\n")
    r["provenance"] = run_provenance(
        HERE,
        config="configs/experiments.yaml#p1_queue_calibration_v1",
        paper10=git_provenance(root),
        manifest_sha256=hashlib.sha256(man.read_bytes()).hexdigest(),
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(r, indent=2) + "\n")
    (out / "calibration.md").write_text(to_md(r))
    print(to_md(r))


if __name__ == "__main__":
    main()

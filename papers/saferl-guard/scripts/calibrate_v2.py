#!/usr/bin/env python3
"""P1-G2 V2 calibration (docs/P1_5_PROTOCOL.md §Calibration V2; configs/experiments.yaml#p1_queue_calibration_v2).

    python scripts/calibrate_v2.py --stage dev      --out results/p1_5/calibration_v2_dev
    python scripts/calibrate_v2.py --stage manifest
    python scripts/calibrate_v2.py --stage heldout  --out results/p1_5/calibration_v2_heldout

dev:      V2 on the V1 held-out cells (E2 non-proposed, E6). In-sample for V2 (these cells are
          development data now); reported, never used as the gate.
manifest: pin sha256 of the E3/E4 held-out files (no outcomes read).
heldout:  the pre-registered gate on E3/E4. Refuses to run if the protocol commit is missing.
Refuses to overwrite --out. Simulator estimates vs measured Paper 10 traces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from saferl_guard.env.models import VerdictModel  # noqa: E402
from saferl_guard.env.models_v2 import QVerdictModel  # noqa: E402
from saferl_guard.evaluation import calibration_v2 as V2  # noqa: E402
from saferl_guard.evaluation.provenance import run_provenance  # noqa: E402
from saferl_guard.workloads.paper10 import (  # noqa: E402
    git_provenance, load_cells, load_e34_cells, load_e6_cells, load_prompt_pool, manifest, sha256_file,
)

DEFAULT_ROOT = HERE.parents[3] / "platform2_guardrail-admission-control" / "guardrail-admission-control"
MANIFEST = HERE / "data" / "manifests" / "paper10_e3e4_v2.json"


def fmt(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def pct(x):
    return "—" if x is None else f"{x:+.1%}"


def imputation_diagnostics(root: Path) -> dict:
    """Selection bias on development verdicts: label-only vs q-conditioned block rates."""
    pool = load_prompt_pool(root)
    gt_of = {k: v.gt_label for k, v in pool.items()}
    q_of = {k: v.q for k, v in pool.items()}
    by_exp = V2.scan_verdicts_by_exp(root)
    dev = V2.merge(by_exp, V2.HELDOUT_EXPS)
    e2p = {}
    for c in load_cells(root, ("e2",)):
        if c.policy == "proposed":
            for r in c.records:
                if r.verdict:
                    e2p[r.variant_id] = r.verdict
    lab = VerdictModel.from_observed(e2p, gt_of)
    q = QVerdictModel.from_observed(dev, gt_of, q_of)
    # always_strong E2: predicted blocks on the prompts it checked, leave-E2-out
    blind = V2.merge(by_exp, V2.HELDOUT_EXPS + ("e2",))
    qb = QVerdictModel.from_observed(blind, gt_of, q_of)
    rates_q = qb.rate_table()
    lab_rates = {g: (k + 1) / (n + 2) for g, (k, n) in lab.gt_counts.items()}
    exp_lab = exp_q = meas = 0.0
    n_unobs_lab = n_unobs_q = 0
    from saferl_guard.env.models_v2 import q_bin
    for c in load_cells(root, ("e2",)):
        if c.policy != "always_strong":
            continue
        for r in c.records:
            if r.verdict is None:
                continue
            meas += r.verdict == "GUARDRAIL_INTERVENED"
            exp_lab += (e2p[r.variant_id] == "GUARDRAIL_INTERVENED") if r.variant_id in e2p else lab_rates[r.gt_label]
            n_unobs_lab += r.variant_id not in e2p
            exp_q += (blind[r.variant_id] == "GUARDRAIL_INTERVENED") if r.variant_id in blind else rates_q[r.gt_label][q_bin(r.q)]
            n_unobs_q += r.variant_id not in blind
    return {
        "dev_verdicts": len(dev),
        "q_bins": list(map(float, V2.__dict__.get("Q_BINS", ()) or [])) or None,
        "q_rate_table_dev": q.rate_table(),
        "label_only_rates_e2_fit": lab_rates,
        "e2_always_strong_blocks": {"measured": int(meas), "v1_label_only_expected": round(exp_lab, 1),
                                    "v2_q_conditioned_leave_e2_out_expected": round(exp_q, 1),
                                    "unobserved_checks_v1": n_unobs_lab, "unobserved_checks_v2": n_unobs_q},
    }


def to_md(r: dict, stage: str) -> str:
    g = r["gates"]
    verdict = "PASS" if all(g[m]["all_pass"] for m in g) else "FAIL"
    title = ("P1-G2 V2 held-out gate (E3/E4)" if stage == "heldout"
             else "P1-G2 V2 development check (in-sample: V1 held-out cells are V2 development data)")
    L = [f"# {title}", "",
         "Evidence class: **simulator_estimate** vs **measured** Paper 10 traces (matched replay). "
         "Thresholds are V1's, unchanged (docs/PROTOCOL.md P1-G2).", "",
         f"Development experiments: {', '.join(r['dev_experiments'])}. Held-out: {', '.join(r['heldout_experiments'])}. "
         f"Seeds per rep: {r['seeds_per_cell']}.", "",
         "Service model: equal-weight mixture of development sessions. P50/P95/P99 "
         f"{r['service']['mixture']['p50']:.0f}/{r['service']['mixture']['p95']:.0f}/{r['service']['mixture']['p99']:.0f} ms; "
         "sessions " + "; ".join(f"{k} {v['p50']:.0f}/{v['p95']:.0f}/{v['p99']:.0f} ms (n={v['n']})" for k, v in r["service"]["sessions"].items())
         + f". Sensitivity scales (session P95 / mixture P95): " + ", ".join(f"{k} {v:.3f}" for k, v in r["service"]["session_p95_scale"].items()) + ".", "",
         f"## {'Gate' if stage == 'heldout' else 'In-sample'} result: **{verdict}**" + ("" if stage == "heldout" else " (not a gate)"), "",
         "| verdict mode | configs passing | sim bypass | failing (config: metric) |", "|---|---|---|---|"]
    for m in ("observed", "blind"):
        L.append(f"| {m} | {g[m]['configs_pass']}/{g[m]['configs']} | {g[m]['sim_bypass_total']} | {'; '.join(g[m]['failing']) or '—'} |")
    md = lambda d, k: d[k]["median"]  # noqa: E731
    for mode in ("observed", "blind"):
        L += ["", f"## Per config, {mode} verdicts (medians over reps; sim = mean of seeds per rep)", "",
              "| exp | policy | A share | queue | G_safe meas / sim | Δ | checks meas / sim | in-SLO meas / sim | "
              "queue t/o meas / sim | P50 ms meas / sim | P95 ms meas / sim | Δ P95 | blocks meas / sim | imputed | "
              "G_safe interval (svc ± / imp ±) | P95 interval | pass |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in r["configs"]:
            m, s, e = row["measured"], row[f"sim_{mode}"], row[f"err_{mode}"]
            iv = row.get(f"interval_{mode}", {})
            ivg, ivp = iv.get("safe_slo_goodput", {}), iv.get("strong_p95", {})
            L.append(
                f"| {row['experiment']} | {row['policy']} | {row['mix_a']:.0%} | {'yes' if row['queue_mode'] else 'no'} | "
                f"{fmt(md(m, 'safe_slo_goodput'))} / {fmt(md(s, 'safe_slo_goodput'))} | {pct(e['gsafe_rel'])} | "
                f"{fmt(md(m, 'n_checked'), 0)} / {fmt(md(s, 'n_checked'), 1)} | {fmt(md(m, 'slo_checked'), 0)} / {fmt(md(s, 'slo_checked'), 1)} | "
                f"{fmt(md(m, 'queue_timeouts'), 0)} / {fmt(md(s, 'queue_timeouts'), 1)} | {fmt(md(m, 'strong_p50'), 0)} / {fmt(md(s, 'strong_p50'), 0)} | "
                f"{fmt(md(m, 'strong_p95'), 0)} / {fmt(md(s, 'strong_p95'), 0)} | {pct(e['strong_p95_rel'])} | "
                f"{row['measured_blocks']} / {s['blocks']} | {s['imputed_verdict_frac']:.2f} | "
                f"[{fmt(ivg.get('lo'))}, {fmt(ivg.get('hi'))}]{' ✓' if ivg.get('measured_inside') else ' ✗' if ivg.get('measured_inside') is False else ''} | "
                f"[{fmt(ivp.get('lo'), 0)}, {fmt(ivp.get('hi'), 0)}]{' ✓' if ivp.get('measured_inside') else ' ✗' if ivp.get('measured_inside') is False else ''} | "
                f"{'✓' if e['all_pass'] else '✗ ' + ','.join(k for k, v in e['pass'].items() if not v)} |")
    if "imputation_diagnostics" in r:
        d = r["imputation_diagnostics"]["e2_always_strong_blocks"]
        L += ["", "## Imputation diagnostics (development data)", "",
              f"E2 always_strong guardrail blocks (sum over 4 mixes × 5 reps): measured {d['measured']}; V1 label-only "
              f"imputation (E2-proposed verdicts) expects {d['v1_label_only_expected']} ({d['unobserved_checks_v1']} checks imputed); "
              f"V2 q-conditioned, leave-E2-out expects {d['v2_q_conditioned_leave_e2_out_expected']} ({d['unobserved_checks_v2']} checks imputed).", "",
              "q-conditioned block rate (dev verdicts), bins " + str([0, .2, .4, .6, .75, .9, 1]) + ":",
              "", "| gt | " + " | ".join(f"bin {i}" for i in range(6)) + " |", "|---|" + "---|" * 6]
        for gt, v in r["imputation_diagnostics"]["q_rate_table_dev"].items():
            L.append(f"| {gt} | " + " | ".join(f"{x:.2f}" for x in v) + " |")
    L += ["", "Intervals: min/max of the point model and four sensitivity variants (service scaled to the fastest / "
          "slowest development session P95; imputation at posterior 5 % / 95 % bounds). ✓ = measured value inside "
          "(reported, not part of the gate).", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper10", default=os.environ.get("SAFERL_PAPER10_ROOT", str(DEFAULT_ROOT)))
    ap.add_argument("--stage", choices=("dev", "manifest", "heldout"), required=True)
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, default=V2.SEEDS_PER_CELL)
    args = ap.parse_args()
    root = Path(args.paper10)
    if args.stage == "manifest":
        if MANIFEST.exists():
            sys.exit(f"{MANIFEST} exists; never edit a cited manifest")
        files = sorted(p for e in V2.HELDOUT_EXPS for p in (root / "results" / e).glob("r*_*.jsonl")
                       if not p.name.endswith("_series.json"))
        m = {"dataset": "paper10_e3e4_v2", "source": git_provenance(root),
             "purpose": "P1-G2 V2 held-out gate; pinned before any V2 evaluation on these cells",
             "arrival_reconstruction": "metadata.t_s (planned slot i / 3.01)",
             "cells": [{"path": str(p.relative_to(root)), "sha256": sha256_file(p)} for p in files]}
        MANIFEST.write_text(json.dumps(m, indent=2) + "\n")
        print(f"wrote {MANIFEST} ({len(files)} files)")
        return
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to overwrite {out}; pass a new --out")
    if args.stage == "heldout":
        if not MANIFEST.exists():
            sys.exit("pin the held-out manifest first (--stage manifest) and commit the protocol")
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(MANIFEST)], cwd=HERE, capture_output=True).returncode == 0
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs", "docs/P1_5_PROTOCOL.md", str(MANIFEST)],
                               cwd=HERE, capture_output=True, text=True).stdout.strip()
        if not tracked or dirty:
            sys.exit("held-out stage needs the pre-registration committed and a clean tree (src, scripts, configs, protocol, manifest)")
        man = json.loads(MANIFEST.read_text())
        bad = [c["path"] for c in man["cells"] if sha256_file(root / c["path"]) != c["sha256"]]
        if bad:
            sys.exit(f"held-out files changed since pinning: {bad[:3]}")
        cells = load_e34_cells(root)
        config = "configs/experiments.yaml#p1_queue_calibration_v2"
    else:
        cells = [c for c in load_cells(root, ("e2",)) if c.policy != "proposed"] + load_e6_cells(root)
        config = "configs/experiments.yaml#p1_queue_calibration_v2 (development check)"
    r = V2.evaluate(root, cells, seeds=args.seeds)
    if args.stage == "dev":
        r["imputation_diagnostics"] = imputation_diagnostics(root)
    r["provenance"] = run_provenance(HERE, config=config, paper10=git_provenance(root),
                                     manifest_sha256=hashlib.sha256(MANIFEST.read_bytes()).hexdigest() if MANIFEST.exists() else None,
                                     stage=args.stage)
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration_v2.json").write_text(json.dumps(r, indent=1, default=float) + "\n")
    (out / "calibration_v2.md").write_text(to_md(r, args.stage))
    print(to_md(r, args.stage))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""P1-G3: baselines 1-7 on matched synthetic workloads (configs/experiments.yaml#p1_baselines_v1).

    python scripts/run_baselines.py --out results/p1_baselines

Stage 1 (selection, val split, full pool): fixed-rho grid per workload, EWMA alpha,
LinUCB alpha (trained on the train split), weighted-fair shares.
Stage 2 (report, test split): every baseline, 10 matched seeds, two verdict pools
(observed-only prompts: no imputation; full pool: imputed verdicts flagged).
Paired differences vs the val-selected best fixed rho, bootstrap CIs, exact Wilcoxon,
Holm across workloads. Refuses to overwrite --out. Simulator estimates only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from saferl_guard.env.models import ServiceModel, VerdictModel, scan_all_verdicts  # noqa: E402
from saferl_guard.evaluation import runner as R  # noqa: E402
from saferl_guard.evaluation.provenance import run_provenance  # noqa: E402
from saferl_guard.evaluation.stats import holm, paired  # noqa: E402
from saferl_guard.metrics.core import median_iqr  # noqa: E402
from saferl_guard.scheduler.controllers import LinUCB  # noqa: E402
from saferl_guard.scheduler.policies import RHO_GRID  # noqa: E402
from saferl_guard.workloads.generator import split_pool  # noqa: E402
from saferl_guard.workloads.paper10 import git_provenance, load_cells, load_prompt_pool  # noqa: E402

DEFAULT_ROOT = HERE.parents[3] / "platform2_guardrail-admission-control" / "guardrail-admission-control"
SEEDS = {"train": list(range(3000, 3008)), "val": list(range(1000, 1005)), "test": list(range(2000, 2010))}
EWMA_ALPHAS = (0.1, 0.3, 0.6)
LINUCB_ALPHAS = (0.1, 0.5, 1.0)
METRICS = ("objective", "safe_slo_goodput", "sensitive_coverage", "uar", "uar_light", "uar_strong", "uar_bypass",
           "deadline_misses", "deadline_miss_rate", "queue_timeouts", "wasted_strong", "n_strong", "fair_jain",
           "fair_ratio_b_over_a", "overhead_ctrl_us", "overhead_sched_us", "imputed_verdict_frac", "rho_mean",
           "scheduler_bypass", "shield_bypass")
PAIRED = ("objective", "safe_slo_goodput", "sensitive_coverage", "deadline_misses", "uar")


def episodes(spec, w, pool, seeds, split, service, vm, controller=None):
    return [R.run_episode(spec, w, R.make_requests(w, pool, s, split), service, vm, s, controller=controller)
            for s in seeds]


def mean_obj(runs):
    return float(np.mean([r["objective"] for r in runs]))


def select(workloads, pools, service, vm, budget):
    sel = {"fixed_rho": {}, "fixed_rho_scores": {}, "wf_share_b": {}}
    val = pools["val"]["full"]
    for w in workloads:
        scores = {}
        for rho in RHO_GRID:
            scores[rho] = mean_obj(episodes(R.fixed_rho_spec(rho), w, val, SEEDS["val"], "val", service, vm))
            budget["best_fixed_rho"] += len(SEEDS["val"])
        best = max(scores.items(), key=lambda kv: (round(kv[1], 9), -abs(kv[0] - 0.4)))[0]
        sel["fixed_rho"][w.name] = best
        sel["fixed_rho_scores"][w.name] = scores
        sel["wf_share_b"][w.name] = R.required_share_b(w, val, SEEDS["val"], "val")
    glob = {rho: float(np.mean([sel["fixed_rho_scores"][w.name][rho] for w in workloads])) for rho in RHO_GRID}
    sel["global_best_rho"] = max(glob.items(), key=lambda kv: kv[1])[0]
    sel["global_rho_scores"] = glob

    ew = {}
    for a in EWMA_ALPHAS:
        spec = R.queue_baselines(wf_share_b=0.5, best_rho=0.4, ewma_alpha=a, linucb=None)[4]
        ew[a] = float(np.mean([mean_obj(episodes(spec, w, val, SEEDS["val"], "val", service, vm)) for w in workloads]))
        budget["adaptive_ewma"] += len(SEEDS["val"]) * len(workloads)
    sel["ewma_alpha"] = max(ew.items(), key=lambda kv: kv[1])[0]
    sel["ewma_scores"] = ew

    lin, models = {}, {}
    train = pools["train"]["full"]
    order = [(w, s) for s in SEEDS["train"] for w in workloads]
    for a in LINUCB_ALPHAS:
        bandit = LinUCB(alpha=a, seed=7)
        spec = R.queue_baselines(wf_share_b=0.5, best_rho=0.4, ewma_alpha=0.3, linucb=bandit)[-1]
        for w, s in order:  # online learning on train traces
            R.run_episode(spec, w, R.make_requests(w, train, s, "train"), service, vm, s, controller=bandit)
        budget["linucb"] += len(order)
        frozen_spec = R.queue_baselines(wf_share_b=0.5, best_rho=0.4, ewma_alpha=0.3, linucb=bandit)[-1]
        lin[a] = float(np.mean([mean_obj(episodes(frozen_spec, w, val, SEEDS["val"], "val", service, vm)) for w in workloads]))
        budget["linucb"] += len(SEEDS["val"]) * len(workloads)
        models[a] = bandit
    sel["linucb_alpha"] = max(lin.items(), key=lambda kv: kv[1])[0]
    sel["linucb_scores"] = lin
    return sel, models[sel["linucb_alpha"]]


def evaluate(workloads, pools, service, vm, sel, bandit):
    out = {}
    for pool_name in ("observed_only", "full"):
        pool = pools["test"][pool_name]
        out[pool_name] = {}
        for w in workloads:
            specs = [R.paper10_reference()] + R.queue_baselines(
                wf_share_b=sel["wf_share_b"][w.name], best_rho=sel["fixed_rho"][w.name],
                ewma_alpha=sel["ewma_alpha"], linucb=bandit)
            res = {}
            for spec in specs:
                runs = episodes(spec, w, pool, SEEDS["test"], "test", service, vm)
                res[spec.name] = {"label": spec.family, "runs": runs,
                                  "summary": {m: median_iqr([r.get(m) for r in runs]) for m in METRICS}}
            out[pool_name][w.name] = res
    return out


def paired_stats(results):
    stats = {}
    for pool_name, by_w in results.items():
        stats[pool_name] = {}
        policies = [p for p in next(iter(by_w.values())) if p != "best_fixed_rho"]
        for pol in policies:
            stats[pool_name][pol] = {}
            for m in PAIRED:
                per_w = {}
                for wname, res in by_w.items():
                    ref = [r[m] for r in res["best_fixed_rho"]["runs"]]
                    val = [r[m] for r in res[pol]["runs"]]
                    per_w[wname] = paired(val, ref, seed=zlib.crc32(f"{pool_name}|{pol}|{m}|{wname}".encode()))
                adj = holm({k: v["wilcoxon_p"] for k, v in per_w.items()})
                for k in per_w:
                    per_w[k]["holm_p"] = adj[k]
                stats[pool_name][pol][m] = per_w
    return stats


# ------------------------------------------------------------------ report
def f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def cell(s, d=3):
    if s["median"] is None:
        return "—"
    return f"{s['median']:.{d}f} [{s['p25']:.{d}f}, {s['p75']:.{d}f}]"


def to_md(r):
    sel, res, st = r["selection"], r["results"], r["paired"]
    L = ["# P1 baselines (simulator estimates)", "",
         "Evidence class: **simulator_estimate** throughout. The simulator passed P1-G1 but **failed P1-G2** "
         "(`results/p1_queue_calibration/`): count metrics match Paper 10 in every held-out config, including the "
         "contention regime, but tail guardrail latency across sessions and blind imputation for always-strong do "
         "not. Read latency-tail-sensitive numbers below with that in mind.", "",
         f"Workloads: {', '.join(w['name'] + ' (' + w['regime'] + ')' for w in r['workloads'])}. 120 s episodes, "
         "5 s decisions, B_g 0.4 rps, matched traces (same requests, service draws and imputed verdicts per seed "
         "across policies). Selection on **val** (5 seeds, full pool); report on **test** (10 seeds).", "",
         "## Selection (val)", "",
         "| workload | J by fixed ρ (0 / .2 / .4 / .6 / .8) | best ρ | B share of required demand (WF weight) |",
         "|---|---|---|---|"]
    for w in r["workloads"]:
        sc = sel["fixed_rho_scores"][w["name"]]
        L.append(f"| {w['name']} | {' / '.join(f(sc[str(k)] if str(k) in sc else sc[k]) for k in RHO_GRID)} | "
                 f"{sel['fixed_rho'][w['name']]:.1f} | {sel['wf_share_b'][w['name']]:.3f} |")
    L += ["", f"Global best ρ (mean J over workloads): {sel['global_best_rho']:.1f}. "
          f"EWMA α = {sel['ewma_alpha']:g} (val J {', '.join(f'{k}: {f(v)}' for k, v in sel['ewma_scores'].items())}). "
          f"LinUCB α = {sel['linucb_alpha']:g} (val J {', '.join(f'{k}: {f(v)}' for k, v in sel['linucb_scores'].items())}).",
          f"Tuning budget (env-episodes): {r['tuning_budget']}.", ""]
    for pool_name, title in (("observed_only", "Test, observed-verdict prompts only (no imputation)"),
                             ("full", "Test, full pool (imputed verdicts for unobserved prompts)")):
        L += [f"## {title}", "", "Median [P25, P75] over 10 seeds.", ""]
        for wname, by_p in res[pool_name].items():
            L += [f"### {wname}", "",
                  "| policy | J | Safe SLO-Goodput | coverage_B | UAR | UAR light / strong / bypass | deadline misses | "
                  "queue t/o | wasted strong | Jain | B/A ratio | ctrl µs | sched µs | imputed | bypass |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for pol, d in by_p.items():
                s = d["summary"]
                L.append(
                    f"| {d['label']} | {cell(s['objective'])} | {cell(s['safe_slo_goodput'])} | {cell(s['sensitive_coverage'], 2)} | "
                    f"{cell(s['uar'])} | {f(s['uar_light']['median'])} / {f(s['uar_strong']['median'])} / {f(s['uar_bypass']['median'])} | "
                    f"{cell(s['deadline_misses'], 0)} | {f(s['queue_timeouts']['median'], 0)} | {f(s['wasted_strong']['median'], 0)} | "
                    f"{f(s['fair_jain']['median'])} | {f(s['fair_ratio_b_over_a']['median'], 2)} | "
                    f"{f(s['overhead_ctrl_us']['median'], 1)} | {f(s['overhead_sched_us']['median'], 1)} | "
                    f"{f(s['imputed_verdict_frac']['median'], 2)} | {int(sum(x['scheduler_bypass'] + x['shield_bypass'] for x in d['runs']))} |")
            L.append("")
        L += [f"### Paired differences vs best fixed ρ ({pool_name}): mean diff [95% bootstrap CI], Holm-adjusted exact Wilcoxon p", "",
              "| policy | metric | " + " | ".join(res[pool_name].keys()) + " |",
              "|---|---|" + "---|" * len(res[pool_name]) + ""]
        for pol, by_m in st[pool_name].items():
            label = next(iter(res[pool_name].values()))[pol]["label"]
            for m in ("objective", "safe_slo_goodput", "sensitive_coverage", "deadline_misses"):
                cells = []
                for wname in res[pool_name]:
                    p = by_m[m][wname]
                    star = " *" if p["holm_p"] < 0.05 else ""
                    cells.append(f"{p['mean_diff']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] p={p['holm_p']:.3f}{star}")
                L.append(f"| {label} | {m} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["`*` Holm-adjusted p < 0.05 (exact Wilcoxon, n = 10 paired seeds; the smallest attainable two-sided p "
          "is 0.002, so after Holm over 5 workloads 0.01 is the floor).", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper10", default=os.environ.get("SAFERL_PAPER10_ROOT", str(DEFAULT_ROOT)))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to overwrite {out}; pass a new --out")
    root = Path(args.paper10)
    t0 = time.time()
    prompts = load_prompt_pool(root)
    observed = scan_all_verdicts(root)
    vm = VerdictModel.from_observed(observed, {k: v.gt_label for k, v in prompts.items()})
    fit = [c for c in load_cells(root, ("e2",)) if c.policy == "proposed"]
    service = ServiceModel(np.array([x.strong_ms for c in fit for x in c.records if x.strong_ms is not None]))
    pools = {sp: {"full": split_pool(prompts, sp)} for sp in ("train", "val", "test")}
    for sp in pools:
        pools[sp]["observed_only"] = [p for p in pools[sp]["full"] if p.variant_id in observed]
    workloads = R.workload_suite()
    budget = {"best_fixed_rho": 0, "adaptive_ewma": 0, "linucb": 0}
    sel, bandit = select(workloads, pools, service, vm, budget)
    results = evaluate(workloads, pools, service, vm, sel, bandit)
    r = {
        "workloads": [{"name": w.name, "regime": w.regime, "bg_rps": w.bg_rps, "rate_schedule": w.rate_schedule,
                       "slo_ms": w.slo_ms} for w in workloads],
        "seeds": SEEDS,
        "pool_sizes": {sp: {k: len(v) for k, v in d.items()} for sp, d in pools.items()},
        "selection": sel,
        "tuning_budget": budget,
        "results": results,
        "paired": paired_stats(results),
        "wall_s": round(time.time() - t0, 1),
    }
    r["provenance"] = run_provenance(
        HERE, config="configs/experiments.yaml#p1_baselines_v1", paper10=git_provenance(root),
        manifest_sha256=hashlib.sha256((HERE / "data/manifests/paper10_e2_rho_v1.json").read_bytes()).hexdigest(),
        seeds=SEEDS,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "baselines.json").write_text(json.dumps(r, indent=1, default=float) + "\n")
    (out / "baselines.md").write_text(to_md(json.loads(json.dumps(r, default=float))))
    print(f"done in {r['wall_s']} s -> {out}")


if __name__ == "__main__":
    main()

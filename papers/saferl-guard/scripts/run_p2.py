#!/usr/bin/env python3
"""P2 fairness-constrained safety scheduling with decoupled budget and concurrency (docs/P2_PROTOCOL.md).

    python scripts/run_p2.py --stage val     --out results/p2/selection
    (commit selection: thresholds, per-unit configs, knobs, clairvoyant schedules)
    python scripts/run_p2.py --stage test    --selection results/p2/selection --out results/p2/test
    python scripts/run_p2.py --stage analyze --selection results/p2/selection --test results/p2/test --out results/p2/analysis

Workloads, seeds, prompt pools and matched traces are exactly P1.5's (catalog v1). No PPO / RL.
--dry runs every stage on val traces only (never test traces). Refuses to overwrite --out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_p15 as P15  # noqa: E402  (workers, traces, pools, helpers)
from saferl_guard.env.models import ServiceModel  # noqa: E402
from saferl_guard.evaluation import p15  # noqa: E402
from saferl_guard.evaluation.provenance import run_provenance  # noqa: E402
from saferl_guard.evaluation.runner import PolicySpec  # noqa: E402
from saferl_guard.scheduler.controllers import CoverageTracker, DemandHeuristic  # noqa: E402
from saferl_guard.scheduler.policies import FixedRho, Paper10Proposed  # noqa: E402
from saferl_guard.scheduler.queueing import DeadlineQueueScheduler  # noqa: E402
from saferl_guard.workloads import p15_catalog as CAT  # noqa: E402
from saferl_guard.workloads.paper10 import git_provenance  # noqa: E402

CONFIG = "configs/experiments.yaml#p2_feasibility_v1"
GRID = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
DISCS = (("fifo_wc", None), ("fifo", None), ("priority", None), ("edf", None),
         ("weighted_fair", 0.3), ("weighted_fair", 0.5), ("weighted_fair", 0.7))
CG_PRIMARY = 2
CG_SWEEP = (1, 2, 4, 8)
LAMBDA = 10.0  # rps per unit of coverage shortfall (penalty >> any G_safe difference)
C_GRID = tuple(round(0.05 * i, 2) for i in range(21))
THR_RULES = {"primary": (0.9, 0.05), "tight": (0.5, 0.0)}  # (val feasibility fraction, margin); tight = secondary
DEMAND_KNOBS = tuple((a, h) for a in (0.3, 0.6) for h in (1.0, 1.5))
TRACKER_KNOBS = tuple((m, s) for m in (0.0, 0.05) for s in (0.2, 0.4))
EPOCH_S = 20.0
PASSES = 3
LIGHT = ("deadline_miss_rate", "queue_timeouts", "n_strong", "n_required", "max_inflight", "concurrency_violations",
         "max_executing", "guardrail_utilization", "budget_utilization", "wasted_strong", "strong_ms_p95", "uar",
         "uar_light", "uar_strong", "uar_bypass", "imputed_verdict_frac")
SVC_SCALE = {"svc_lo": 0.917, "svc_hi": 1.063}  # fastest / slowest development session P95 ratio (P1-G2 V2)


def overrides(cg: int = CG_PRIMARY, variant: str = "primary") -> dict | None:
    if variant == "v1_model":
        return None  # P1.5 resource model, unchanged
    o = {"resource_model": "decoupled", "serialize_guardrail": False, "borrow": "idle", "concurrency": cg}
    if variant == "lock":
        o["serialize_guardrail"] = True
    if variant == "borrow_none":
        o["borrow"] = "none"
    return o


def disc_name(d: str, w) -> str:
    return d if w is None else f"{d}{w:g}"


def static_desc(rho: float, d: str, w) -> tuple:
    return ("static", rho, d, w)


def make_policy(desc: tuple, thr: dict | None) -> PolicySpec:
    sched = lambda: DeadlineQueueScheduler(estimator="refill")  # noqa: E731
    kind = desc[0]
    if kind == "static":
        _, rho, d, w = desc
        wf = {"A": 1.0 - w, "B": w} if w is not None else {"A": 1.0, "B": 1.0}
        return PolicySpec(f"static_{rho:.1f}_{disc_name(d, w)}", "static", sched, lambda: FixedRho(rho), discipline=d,
                          wf_weights=wf, initial_rho=rho)
    if kind == "p10":
        return PolicySpec("paper10_rho0.4", "Paper 10 ρ=0.4 reject mode", Paper10Proposed, lambda: FixedRho(0.4),
                          queue=False, discipline="paper10_poll", initial_rho=0.4)
    if kind == "demand":
        _, a, h, d = desc
        return PolicySpec("demand", "demand heuristic", sched, lambda: DemandHeuristic(a, h), discipline=d, initial_rho=0.4)
    if kind == "tracker":
        _, m, st = desc
        return PolicySpec("tracker", "coverage tracker + EDF", sched,
                          lambda: CoverageTracker(thr["c_A"], thr["c_B"], margin=m, step=st), discipline="edf", initial_rho=0.4)
    if kind == "schedule":
        _, schedule, d, w, name = desc
        wf = {"A": 1.0 - w, "B": w} if w is not None else {"A": 1.0, "B": 1.0}
        return PolicySpec(name, name, sched, lambda: p15.ScheduleController(tuple(schedule), EPOCH_S), discipline=d,
                          wf_weights=wf, initial_rho=schedule[0])
    raise ValueError(kind)


def score(r: dict, thr: dict) -> float:
    ca = r.get("coverage_A")
    cb = r.get("sensitive_coverage")
    ca = 1.0 if ca is None else ca
    cb = 1.0 if cb is None else cb
    return r["safe_slo_goodput"] - LAMBDA * (max(0.0, thr["c_A"] - ca) + max(0.0, thr["c_B"] - cb))


def _service(name: str):
    if name in SVC_SCALE:
        return ServiceModel(P15._E["service"]["e2fit"].samples_ms * SVC_SCALE[name])
    return P15._E["service"][name]


def job_ep(task: dict) -> dict:
    sc, (reqs, _) = P15.traces(task["sid"], task["split"], task["seed"], task.get("pool", "full"))
    r = p15.run_episode(make_policy(task["policy"], task.get("thr")), sc, reqs, _service(task.get("service", "e2fit")),
                        P15._E["vm"][task.get("verdict", "v1")], task["seed"], detail=task.get("detail", False),
                        overrides=overrides(task.get("cg", CG_PRIMARY), task.get("variant", "primary")), extra_keys=LIGHT)
    return {"key": task["key"], "res": r}


def _sched_score(sc, reqs, seed, d, w, thr, cg, schedule):
    r = p15.run_episode(make_policy(("schedule", schedule, d, w, "oracle"), thr), sc, reqs, P15._E["service"]["e2fit"],
                        P15._E["vm"]["v1"], seed, detail=False, overrides=overrides(cg))
    return score(r, thr)


def job_oracle(task: dict) -> dict:
    sc, (reqs, _) = P15.traces(task["sid"], task["split"], task["seed"], "full")
    d, w, thr = task["disc"], task["w"], task["thr"]
    n = int(np.ceil(sc.duration_s / EPOCH_S))
    o = p15.coordinate_ascent(lambda s: _sched_score(sc, reqs, task["seed"], d, w, thr, CG_PRIMARY, s), n,
                              max_passes=PASSES, grid=GRID)
    ep = p15.run_episode(make_policy(("schedule", o["schedule"], d, w, "oracle"), thr), sc, reqs, P15._E["service"]["e2fit"],
                         P15._E["vm"]["v1"], task["seed"], detail=True, overrides=overrides(CG_PRIMARY))
    return {"key": task["key"], "res": {"schedule": list(o["schedule"]), "score": o["score"], "evals": o["evals"],
                                        "static_scores": {str(k): v for k, v in o["static_scores"].items()},
                                        "hindsight_static_rho": o["hindsight_static_rho"],
                                        "hindsight_static_score": o["hindsight_static_score"], "episode": ep}}


def job_clairvoyant(task: dict) -> dict:
    sc = P15.scenario(task["sid"])
    tr = [(P15.traces(task["sid"], "val", s, "full")[1][0], s) for s in task["seeds"]]
    d, w, thr = task["disc"], task["w"], task["thr"]
    n = int(np.ceil(sc.duration_s / EPOCH_S))
    o = p15.coordinate_ascent(lambda s: float(np.mean([_sched_score(sc, r, sd, d, w, thr, CG_PRIMARY, s) for r, sd in tr])),
                              n, max_passes=PASSES, grid=GRID)
    return {"key": task["key"], "res": {"schedule": list(o["schedule"]), "val_score": o["score"], "evals": o["evals"]}}


# ------------------------------------------------------------------ selection helpers
def unit_means(res: dict, prefix: str, pairs_: list, metrics=("safe_slo_goodput", "coverage_A", "sensitive_coverage")) -> dict:
    """{unit: {metric: mean over that unit's traces}} for result keys f'{prefix}|{sid}|{seed}'."""
    acc: dict = {}
    for sid, seeds in pairs_:
        u = P15.group_of(sid)
        for s in seeds:
            r = res[f"{prefix}|{sid}|{s}"]
            for m in metrics:
                v = r.get(m)
                if m in ("coverage_A", "sensitive_coverage") and v is None:
                    v = 1.0
                acc.setdefault(u, {}).setdefault(m, []).append(v)
    return {u: {m: float(np.mean(v)) for m, v in d.items()} for u, d in acc.items()}


def choose_thresholds(grid_means: dict, feas_frac: float, margin: float) -> dict:
    """Pre-registered rule (P2_PROTOCOL §4): max c_A + c_B with c_B >= c_A, feasible (some static config meets
    both in the val mean) for >= feas_frac of val units; ties -> larger c_B, then c_A; then subtract margin."""
    units = sorted({u for cfg in grid_means.values() for u in cfg})
    best = None
    for ca in C_GRID:
        for cb in C_GRID:
            if cb < ca:
                continue
            feas = sum(1 for u in units if any(grid_means[c][u]["coverage_A"] >= ca - 1e-12 and
                                               grid_means[c][u]["sensitive_coverage"] >= cb - 1e-12 for c in grid_means))
            if feas / len(units) >= feas_frac:
                key = (round(ca + cb, 6), cb, ca)
                if best is None or key > best[0]:
                    best = (key, ca, cb, feas)
    _, ca, cb, feas = best
    return {"frontier_c_A": ca, "frontier_c_B": cb, "frontier_feasible_units": feas, "n_units": len(units),
            "feas_frac": feas_frac, "margin": margin,
            "c_A": round(max(0.0, ca - margin), 4), "c_B": round(max(0.0, cb - margin), 4)}


def select_config(means_by_cfg: dict, unit: str, thr: dict, cfgs: list) -> tuple[str, bool]:
    """Max val G_safe among configs meeting both thresholds in the val mean; else conservative fallback
    = argmax min(cov_A / c_A, cov_B / c_B) (closest to feasibility), ties by G_safe."""
    feas = [c for c in cfgs if means_by_cfg[c][unit]["coverage_A"] >= thr["c_A"] - 1e-12
            and means_by_cfg[c][unit]["sensitive_coverage"] >= thr["c_B"] - 1e-12]
    if feas:
        return max(feas, key=lambda c: (means_by_cfg[c][unit]["safe_slo_goodput"], -abs(float(c.split("|")[0]) - 0.4))), True

    def ratio(c):
        m = means_by_cfg[c][unit]
        ra = m["coverage_A"] / thr["c_A"] if thr["c_A"] > 0 else 1e9
        rb = m["sensitive_coverage"] / thr["c_B"] if thr["c_B"] > 0 else 1e9
        return (min(ra, rb), m["safe_slo_goodput"])

    return max(cfgs, key=ratio), False


def cfg_key(rho, d, w) -> str:
    return f"{rho:.1f}|{d}|{'' if w is None else w}"


def parse_cfg(k: str):
    r, d, w = k.split("|")
    return float(r), d, (float(w) if w else None)


# ------------------------------------------------------------------ stage: val
def stage_val(root: str, out: Path) -> None:
    val = P15.pairs("val")
    cfgs = [cfg_key(r, d, w) for r in GRID for d, w in DISCS]
    print("static grid on val, all C_g", flush=True)
    tasks = [{"key": f"{cg}|{c}|{sid}|{s}", "sid": sid, "split": "val", "seed": s, "cg": cg, "policy": static_desc(*parse_cfg(c))}
             for cg in CG_SWEEP for c in cfgs for sid, seeds in val for s in seeds]
    res = P15.run_jobs(job_ep, tasks, root, "static grid")
    means = {cg: {c: unit_means(res, f"{cg}|{c}", val) for c in cfgs} for cg in CG_SWEEP}
    thrs = {k: choose_thresholds(means[CG_PRIMARY], *v) for k, v in THR_RULES.items()}
    print("thresholds", thrs, flush=True)
    units = sorted(means[CG_PRIMARY][cfgs[0]])
    sel: dict = {"thresholds": thrs, "grid": list(GRID), "disciplines": [list(x) for x in DISCS], "lambda": LAMBDA,
                 "val_means": {str(cg): means[cg] for cg in CG_SWEEP}, "selection": {}, "tracker_knobs": {},
                 "knob_val_scores": {}, "clairvoyant": {}}
    for tk, thr in thrs.items():
        opt: dict = {}
        for cg in (CG_SWEEP if tk == "primary" else (CG_PRIMARY,)):
            opt[str(cg)] = {}
            for u in units:
                c, f = select_config(means[cg], u, thr, cfgs)
                per_d = {}
                for d, w in DISCS:
                    cd, fd = select_config(means[cg], u, thr, [cfg_key(r, d, w) for r in GRID])
                    per_d[disc_name(d, w)] = {"config": cd, "feasible_val": fd}
                opt[str(cg)][u] = {"opt_static": c, "opt_static_feasible_val": f, "per_discipline": per_d,
                                   "feasible_configs_val": [x for x in cfgs if means[cg][x][u]["coverage_A"] >= thr["c_A"]
                                                            and means[cg][x][u]["sensitive_coverage"] >= thr["c_B"]]}
        sel["selection"][tk] = opt
    print("heuristic knobs on val (C_g = 2)", flush=True)
    tasks = []
    for a, h in DEMAND_KNOBS:
        tasks += [{"key": f"demand|{a}|{h}|{sid}|{s}", "sid": sid, "split": "val", "seed": s, "policy": ("demand", a, h, "fifo_wc")}
                  for sid, seeds in val for s in seeds]
    for tk, thr in thrs.items():
        for m, st in TRACKER_KNOBS:
            tasks += [{"key": f"tracker-{tk}|{m}|{st}|{sid}|{s}", "sid": sid, "split": "val", "seed": s, "policy": ("tracker", m, st),
                       "thr": thr} for sid, seeds in val for s in seeds]
    res2 = P15.run_jobs(job_ep, tasks, root, "knobs")

    def mean_score(prefix, thr):
        per = {}
        for sid, seeds in val:
            per.setdefault(P15.group_of(sid), []).extend(score(res2[f"{prefix}|{sid}|{s}"], thr) for s in seeds)
        return float(np.mean([np.mean(v) for v in per.values()]))

    dsc = {f"{a}|{h}": mean_score(f"demand|{a}|{h}", thrs["primary"]) for a, h in DEMAND_KNOBS}
    sel["demand_knobs"] = [float(x) for x in max(dsc, key=dsc.get).split("|")]
    sel["knob_val_scores"]["demand"] = dsc
    for tk, thr in thrs.items():
        tsc = {f"{m}|{st}": mean_score(f"tracker-{tk}|{m}|{st}", thr) for m, st in TRACKER_KNOBS}
        sel["tracker_knobs"][tk] = [float(x) for x in max(tsc, key=tsc.get).split("|")]
        sel["knob_val_scores"][f"tracker-{tk}"] = tsc
    print("clairvoyant schedules (fit on val)", flush=True)
    ctasks = []
    for tk, thr in thrs.items():
        for sid, seeds in val:
            if sid.startswith("W7-"):
                continue
            r, d, w = parse_cfg(sel["selection"][tk][str(CG_PRIMARY)][sid]["opt_static"])
            ctasks.append({"key": f"{tk}|{sid}", "sid": sid, "seeds": seeds, "disc": d, "w": w, "thr": thr})
    cv = P15.run_jobs(job_clairvoyant, ctasks, root, "clairvoyant")
    for k, v in cv.items():
        tk, sid = k.split("|", 1)
        sel["clairvoyant"].setdefault(tk, {})[sid] = v
    sel["tuning_budget_episodes"] = {"static_grid": len(res), "knobs": len(res2),
                                     "clairvoyant": int(sum(v["evals"] for d in sel["clairvoyant"].values() for v in d.values()) * len(CAT.SEEDS["val"]))}
    sel["provenance"] = run_provenance(HERE, config=CONFIG, paper10=git_provenance(Path(root)), stage="val")
    out.mkdir(parents=True, exist_ok=True)
    P15.dump(out / "selection.json", sel)
    summary = {tk: {u: o[str(CG_PRIMARY)][u]["opt_static"] + ("" if o[str(CG_PRIMARY)][u]["opt_static_feasible_val"] else " (FALLBACK)")
                    for u in units} for tk, o in sel["selection"].items()}
    print(json.dumps({"thresholds": thrs, "demand": sel["demand_knobs"], "tracker": sel["tracker_knobs"], "opt_static": summary}, indent=1))


# ------------------------------------------------------------------ stage: test
def deployable(sel: dict, u: str, cg: int, tk: str = "primary") -> dict[str, tuple]:
    o = sel["selection"][tk][str(cg)][u]
    pd = o["per_discipline"]
    a, h = sel["demand_knobs"]
    m, st = sel["tracker_knobs"][tk]
    thr = sel["thresholds"][tk]
    best_fcfs_wc = parse_cfg(pd["fifo_wc"]["config"])
    return {
        "paper10_rho0.4": ("p10",),
        "best_fixed_rho": static_desc(*best_fcfs_wc),
        "fcfs": static_desc(*parse_cfg(pd["fifo"]["config"])),
        "strict_priority": static_desc(*parse_cfg(pd["priority"]["config"])),
        "edf": static_desc(*parse_cfg(pd["edf"]["config"])),
        "weighted_fair": static_desc(*max((parse_cfg(pd[k]["config"]) for k in pd if k.startswith("weighted_fair")),
                                          key=lambda c: sel["val_means"][str(cg)][cfg_key(*c)][u]["safe_slo_goodput"]
                                          if (sel["val_means"][str(cg)][cfg_key(*c)][u]["coverage_A"] >= thr["c_A"]
                                              and sel["val_means"][str(cg)][cfg_key(*c)][u]["sensitive_coverage"] >= thr["c_B"])
                                          else -1e9 + sel["val_means"][str(cg)][cfg_key(*c)][u]["sensitive_coverage"])),
        "demand_heuristic": ("demand", a, h, "fifo_wc"),
        "deadline_aware_tracker": ("tracker", m, st),
        "opt_static": static_desc(*parse_cfg(o["opt_static"])),
    }


def stage_test(root: str, sel_dir: Path, out: Path) -> None:
    if not P15.DRY:
        head = P15.guard_clean(["src", "scripts", "configs", "docs/P2_PROTOCOL.md", str(sel_dir)])
        if subprocess.run(["git", "ls-files", "--error-unmatch", str(sel_dir / "selection.json")], cwd=HERE,
                          capture_output=True).returncode:
            sys.exit("selection.json must be committed before test evaluation")
    else:
        head = "dry-run"
    sel = P15.load(sel_dir / "selection.json")
    thrs = sel["thresholds"]
    test = P15.pairs("test")
    tsplit = P15.test_split()
    cfgs = [cfg_key(r, d, w) for r in GRID for d, w in DISCS]
    out.mkdir(parents=True, exist_ok=True)
    T = lambda key, sid, s, pol, thr, **kw: dict(key=key, sid=sid, split=tsplit, seed=s, policy=pol, thr=thr, **kw)  # noqa: E731
    opt0 = lambda tk, u: parse_cfg(sel["selection"][tk][str(CG_PRIMARY)][u]["opt_static"])  # noqa: E731
    tasks = []
    for sid, seeds in test:
        u = P15.group_of(sid)
        for s in seeds:
            for tk, thr in thrs.items():  # A: deployable baselines per threshold set, full detail
                for name, desc in deployable(sel, u, CG_PRIMARY, tk).items():
                    tasks.append(T(f"{tk}|{sid}|{s}|{name}", sid, s, desc, thr, detail=True))
                cv = sel["clairvoyant"][tk].get(u)
                if cv:
                    r0, d0, w0 = opt0(tk, u)
                    tasks.append(T(f"{tk}|{sid}|{s}|clairvoyant", sid, s, ("schedule", cv["schedule"], d0, w0, "clairvoyant"), thr, detail=True))
            dets = {opt0(tk, u)[1:] for tk in thrs}
            for c in cfgs:  # static grid (detail at the opt disciplines: phase landscape)
                r, d, w = parse_cfg(c)
                tasks.append(T(f"grid|{sid}|{s}|grid:{c}", sid, s, static_desc(r, d, w), thrs["primary"], detail=(d, w) in dets))
            for r in (0.0, 0.2, 0.4, 0.6, 0.8):  # C: V1/P1.5 resource model reference (RQ1)
                tasks.append(T(f"v1_model|{sid}|{s}|fixed_{r:.1f}", sid, s, static_desc(r, "fifo_wc", None), thrs["primary"], variant="v1_model"))
            for cg in (1, 4, 8):  # D: concurrency sweep (primary thresholds)
                dep_cg = deployable(sel, u, cg)
                for c in cfgs:
                    tasks.append(T(f"cg{cg}|{sid}|{s}|grid:{c}", sid, s, static_desc(*parse_cfg(c)), thrs["primary"], cg=cg))
                for name in ("opt_static", "demand_heuristic", "deadline_aware_tracker", "paper10_rho0.4"):
                    tasks.append(T(f"cg{cg}|{sid}|{s}|{name}", sid, s, dep_cg[name], thrs["primary"], cg=cg))
    print("deployable + grid + V1 reference + C_g sweep", flush=True)
    res = P15.run_jobs(job_ep, tasks, root, "episodes")
    print("approximate hindsight oracle (per threshold set)", flush=True)
    otasks = []
    for tk, thr in thrs.items():
        for sid, seeds in test:
            r0, d0, w0 = opt0(tk, P15.group_of(sid))
            otasks += [{"key": f"{tk}|{sid}|{s}", "sid": sid, "split": tsplit, "seed": s, "disc": d0, "w": w0, "thr": thr} for s in seeds]
    orc = P15.run_jobs(job_oracle, otasks, root, "oracle")
    P15.dump(out / "oracle.json.gz", orc)
    thr = thrs["primary"]
    print("sensitivity variants", flush=True)
    variants = [("observed_only", "v1", "e2fit", "primary"), ("full", "v2q", "e2fit", "primary"), ("full", "none", "e2fit", "primary"),
                ("full", "block", "e2fit", "primary"), ("full", "v1", "v2mix", "primary"), ("full", "v1", "svc_lo", "primary"),
                ("full", "v1", "svc_hi", "primary"), ("full", "v1", "e2fit", "lock"), ("full", "v1", "e2fit", "borrow_none")]
    stasks = []
    for pool, verdict, service, variant in variants:
        vk = f"{pool}/{verdict}/{service}/{variant}"
        for sid, seeds in test:
            u = P15.group_of(sid)
            dep = deployable(sel, u, CG_PRIMARY)
            r0, d0, w0 = opt0("primary", u)
            cv = sel["clairvoyant"]["primary"].get(u)
            for s in seeds:
                pols = dict(dep)
                pols.update({f"grid:{cfg_key(r, d0, w0)}": static_desc(r, d0, w0) for r in GRID})
                pols["oracle_schedule"] = ("schedule", orc[f"primary|{sid}|{s}"]["schedule"], d0, w0, "oracle_schedule")
                if cv:
                    pols["clairvoyant"] = ("schedule", cv["schedule"], d0, w0, "clairvoyant")
                for name, desc in pols.items():
                    stasks.append(T(f"{vk}|{sid}|{s}|{name}", sid, s, desc, thr, pool=pool, verdict=verdict, service=service,
                                    variant=variant))
    res.update(P15.run_jobs(job_ep, stasks, root, "sensitivity"))
    P15.dump(out / "episodes.json.gz", res)
    P15.dump(out / "provenance.json", run_provenance(HERE, config=CONFIG, paper10=git_provenance(Path(root)), stage="test",
                                                     code_commit_at_start=head,
                                                     selection_sha256=hashlib.sha256((sel_dir / "selection.json").read_bytes()).hexdigest()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper10", default=os.environ.get("SAFERL_PAPER10_ROOT", str(P15.DEFAULT_ROOT)))
    ap.add_argument("--stage", choices=("val", "test", "analyze"), required=True)
    ap.add_argument("--selection")
    ap.add_argument("--test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true", help="every stage on val traces only (2 seeds, few units)")
    args = ap.parse_args()
    P15.DRY = args.dry
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to overwrite {out}; pass a new --out")
    t0 = time.time()
    if args.stage == "val":
        stage_val(args.paper10, out)
    elif args.stage == "test":
        stage_test(args.paper10, Path(args.selection), out)
    else:
        from p2_analysis import analyze

        analyze(Path(args.selection), Path(args.test), out)
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()

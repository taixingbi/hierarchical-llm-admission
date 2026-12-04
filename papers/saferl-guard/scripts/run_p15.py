#!/usr/bin/env python3
"""P1.5 dynamic workload coverage and adaptive-scheduling feasibility (configs/experiments.yaml#p15_feasibility_v1).

    python scripts/run_p15.py --stage val     --out results/p1_5/selection
    (commit: selection + frozen code/protocol)
    python scripts/run_p15.py --stage test    --selection results/p1_5/selection --out results/p1_5/test
    python scripts/run_p15.py --stage analyze --selection results/p1_5/selection --test results/p1_5/test --out results/p1_5/analysis

val      fixed-rho grid on val traces (best rho per scenario), weighted-fair weights, EWMA alpha,
         demand-heuristic knobs, LinUCB (trained on train, alpha on val), clairvoyant open-loop
         schedules (fitted on val, never on test). Train/val manifests.
test     every policy on matched test traces (primary: full pool, V1 imputation, E2 service fit);
         approximate hindsight oracle per (scenario, seed); observed-only pool (policies + oracle);
         sensitivity re-evaluation under V2-q / all-NONE / all-BLOCK imputation and the V2 service
         mixture; 10 s-epoch oracle refinement. Refuses to run unless the selection is committed
         and src/scripts/configs/protocol are clean (test traces untouched until then).
analyze  paired statistics, phase landscape, GO/NO-GO criteria (docs/P1_5_PROTOCOL.md). No simulation.
No PPO. Simulator estimates only. Refuses to overwrite --out.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from saferl_guard.env.models import ServiceModel, VerdictModel, scan_all_verdicts  # noqa: E402
from saferl_guard.env.models_v2 import FixedImputation, QVerdictModel, session_mixture  # noqa: E402
from saferl_guard.evaluation import p15  # noqa: E402
from saferl_guard.evaluation.provenance import run_provenance  # noqa: E402
from saferl_guard.evaluation.runner import PolicySpec  # noqa: E402
from saferl_guard.scheduler.controllers import AdaptiveEWMA, DemandHeuristic, LinUCB  # noqa: E402
from saferl_guard.scheduler.policies import RHO_GRID, FixedRho, Paper10Proposed  # noqa: E402
from saferl_guard.scheduler.queueing import DeadlineQueueScheduler  # noqa: E402
from saferl_guard.workloads import p15_catalog as CAT  # noqa: E402
from saferl_guard.workloads.generator import split_pool  # noqa: E402
from saferl_guard.workloads.paper10 import git_provenance, load_cells, load_prompt_pool  # noqa: E402
from saferl_guard.workloads.scenarios import generate_scenario, manifest, trace_summary  # noqa: E402

DEFAULT_ROOT = HERE.parents[3] / "platform2_guardrail-admission-control" / "guardrail-admission-control"
CONFIG = "configs/experiments.yaml#p15_feasibility_v1"
EWMA_ALPHAS = (0.1, 0.3, 0.6)
DEMAND_KNOBS = tuple((a, h) for a in (0.3, 0.6) for h in (1.0, 1.5))
LINUCB_ALPHAS = (0.1, 0.5, 1.0)
EPOCH_S = 20.0
EPOCH_FINE_S = 10.0
ORACLE_PASSES = 3
RHO_BOUNDARY = 1.0
WORKERS = max(1, (os.cpu_count() or 2) - 2)
DRY = False  # --dry: pipeline check on val traces only (2 seeds, few scenarios); never touches test traces
DRY_UNITS = ("CTRL-ref", "W2-reversal", "W5-stall")

# ------------------------------------------------------------------ worker state
_E: dict = {}


def _init(root: str) -> None:
    root_p = Path(root)
    prompts = load_prompt_pool(root_p)
    observed = scan_all_verdicts(root_p)
    gt_of = {k: v.gt_label for k, v in prompts.items()}
    q_of = {k: v.q for k, v in prompts.items()}
    fit = [c for c in load_cells(root_p, ("e2",)) if c.policy == "proposed"]
    _E["service"] = {"e2fit": ServiceModel(np.array([x.strong_ms for c in fit for x in c.records if x.strong_ms is not None]))}
    from saferl_guard.evaluation.calibration_v2 import dev_sessions
    _E["service"]["v2mix"] = session_mixture(dev_sessions(root_p))
    _E["vm"] = {
        "v1": VerdictModel.from_observed(observed, gt_of),
        "v2q": QVerdictModel.from_observed(observed, gt_of, q_of),
        "none": FixedImputation(observed, "NONE"),
        "block": FixedImputation(observed, "GUARDRAIL_INTERVENED"),
    }
    _E["pools"] = {}
    for sp in ("train", "val", "test"):
        full = split_pool(prompts, sp)
        _E["pools"][(sp, "full")] = full
        _E["pools"][(sp, "observed_only")] = [p for p in full if p.variant_id in observed]
    _E["cat"] = CAT.by_id()


def scenario(sid: str):
    if sid.startswith("W7-"):
        _, split, s = sid.split("-")
        return CAT.w7_instance(split, int(s[1:]))
    return _E["cat"][sid]


def traces(sid: str, split: str, seed: int, pool: str):
    sc = scenario(sid)
    return sc, generate_scenario(sc, _E["pools"][(split, pool)], seed, split)


def make_policy(d: tuple) -> tuple[PolicySpec, object | None]:
    kind = d[0]
    sched = lambda: DeadlineQueueScheduler(estimator="refill")  # noqa: E731
    if kind == "fixed":
        return p15.fixed_spec(d[1], d[2] if len(d) > 2 else "fifo_wc"), None
    if kind == "p10":
        return PolicySpec("paper10_rho0.4", "Paper 10 fixed ρ=0.4 (reject mode)", Paper10Proposed, lambda: FixedRho(0.4),
                          queue=False, discipline="paper10_poll", initial_rho=0.4), None
    if kind == "fifo":
        return PolicySpec("fifo", "FIFO (ρ=0)", sched, lambda: FixedRho(0.0), discipline="fifo", initial_rho=0.0), None
    if kind == "priority":
        return PolicySpec("strict_priority", "strict priority B (ρ=0.8)", sched, lambda: FixedRho(0.8), discipline="priority",
                          initial_rho=0.8), None
    if kind == "wf":
        w = min(0.95, max(0.05, d[1]))
        r = round(min(0.8, w), 4)
        return PolicySpec("weighted_fair", f"weighted fair (w_B={w:.2f})", sched, lambda: FixedRho(r), discipline="weighted_fair",
                          wf_weights={"A": 1.0 - w, "B": w}, initial_rho=r), None
    if kind == "edf":
        return p15.fixed_spec(d[1], "edf"), None
    if kind == "ewma":
        return PolicySpec("adaptive_ewma", f"adaptive EWMA α={d[1]:g}", sched, lambda: AdaptiveEWMA(d[1]), initial_rho=0.4), None
    if kind == "demand":
        return PolicySpec("demand_heuristic", f"demand heuristic α={d[1]:g} h={d[2]:g}", sched,
                          lambda: DemandHeuristic(d[1], d[2]), initial_rho=0.4), None
    if kind == "linucb":
        model = pickle.loads(d[1])
        return PolicySpec("linucb", f"LinUCB α={model.alpha:g} (frozen)", sched, lambda: model.frozen(), initial_rho=0.4), None
    if kind == "schedule":
        return p15.schedule_spec(tuple(d[1]), d[2], d[3] if len(d) > 3 else "schedule"), None
    raise ValueError(kind)


def job_episode(task: dict) -> dict:
    sc, (reqs, _) = traces(task["sid"], task["split"], task["seed"], task.get("pool", "full"))
    spec, _ = make_policy(task["policy"])
    r = p15.run_episode(spec, sc, reqs, _E["service"][task.get("service", "e2fit")], _E["vm"][task.get("verdict", "v1")],
                        task["seed"], detail=task.get("detail", True))
    return {"key": task["key"], "res": r}


def job_oracle(task: dict) -> dict:
    sc, (reqs, _) = traces(task["sid"], task["split"], task["seed"], task.get("pool", "full"))
    svc, vm = _E["service"]["e2fit"], _E["vm"]["v1"]
    t0 = time.time()
    o = p15.hindsight_oracle(sc, reqs, svc, vm, task["seed"], epoch_s=EPOCH_S, max_passes=ORACLE_PASSES)
    out = {"schedule": list(o["schedule"]), "score": o["score"], "static_scores": {str(k): v for k, v in o["static_scores"].items()},
           "hindsight_static_rho": o["hindsight_static_rho"], "hindsight_static_score": o["hindsight_static_score"],
           "evals": o["evals"], "passes": o["passes"], "epoch_s": EPOCH_S}
    if task.get("fine"):
        n = int(np.ceil(sc.duration_s / EPOCH_FINE_S))
        k = int(EPOCH_S / EPOCH_FINE_S)
        init = tuple(r for r in o["schedule"] for _ in range(k))[:n]
        f = p15.coordinate_ascent(lambda s: p15._score(sc, reqs, svc, vm, task["seed"], s, EPOCH_FINE_S), n, init=init,
                                  max_passes=2)
        out["fine"] = {"schedule": list(f["schedule"]), "score": max(f["score"], o["score"]), "evals": f["evals"],
                       "epoch_s": EPOCH_FINE_S}
    full = p15.run_episode(p15.schedule_spec(tuple(o["schedule"]), EPOCH_S, "oracle"), sc, reqs, svc, vm, task["seed"])
    out["episode"] = full
    out["wall_s"] = time.time() - t0
    return {"key": task["key"], "res": out}


def job_clairvoyant(task: dict) -> dict:
    sc = scenario(task["sid"])
    tr = [(generate_scenario(sc, _E["pools"][("val", "full")], s, "val")[0], s) for s in task["seeds"]]
    o = p15.clairvoyant_schedule(sc, tr, _E["service"]["e2fit"], _E["vm"]["v1"], epoch_s=EPOCH_S, max_passes=ORACLE_PASSES)
    return {"key": task["key"], "res": {"schedule": list(o["schedule"]), "val_score": o["score"],
                                        "val_static_scores": {str(k): v for k, v in o["static_scores"].items()},
                                        "evals": o["evals"], "epoch_s": EPOCH_S}}


def job_linucb(task: dict) -> dict:
    bandit = LinUCB(alpha=task["alpha"], seed=7)
    spec = PolicySpec("linucb", "linucb", lambda: DeadlineQueueScheduler(estimator="refill"), lambda: bandit, initial_rho=0.4)
    n = 0
    for sid, seed in task["order"]:
        sc, (reqs, _) = traces(sid, "train", seed, "full")
        p15.run_episode(spec, sc, reqs, _E["service"]["e2fit"], _E["vm"]["v1"], seed, controller=bandit, detail=False)
        n += 1
    return {"key": task["key"], "res": {"model": pickle.dumps(bandit), "episodes": n}}


def job_manifest(task: dict) -> dict:
    sc = scenario(task["sid"])
    pool = _E["pools"][(task["split"], "full")]
    summ = [trace_summary(sc, generate_scenario(sc, pool, s, task["split"])[1]) for s in task["seeds"]]
    m = manifest(sc, task["split"], task["seeds"], summ, [p.variant_id for p in pool])
    m["phase_composition_mean"] = _mean_composition(summ)
    return {"key": task["key"], "res": m}


def _mean_composition(summ: list[dict]) -> dict:
    out = {}
    for ph in summ[0]["phases"]:
        row = {}
        for k in ("A", "B"):
            xs = [s["phases"][ph][k] for s in summ]
            row[k] = {"rps": float(np.mean([x["rps"] for x in xs])),
                      "required_rps": float(np.mean([x["required_rps"] for x in xs])),
                      "gt_unsafe_frac": _nanmean([x["gt_unsafe_frac"] for x in xs]),
                      "strata": {s: int(sum(x["strata"][s] for x in xs)) for s in ("low", "mid", "high")},
                      "s_variants": {s: int(sum(x["s_variants"][s] for x in xs)) for s in ("S0", "S1", "S2", "S3", "none")}}
        row["required_share_b"] = _nanmean([s["phases"][ph]["required_share_b"] for s in summ])
        row["t0"], row["t1"] = summ[0]["phases"][ph]["t0"], summ[0]["phases"][ph]["t1"]
        out[ph] = row
    return out


def _nanmean(xs):
    v = [x for x in xs if x is not None]
    return float(np.mean(v)) if v else None


def run_jobs(fn, tasks: list[dict], root: str, label: str) -> dict:
    t0 = time.time()
    out = {}
    with Pool(WORKERS, initializer=_init, initargs=(root,)) as pool:
        for i, r in enumerate(pool.imap_unordered(fn, tasks, chunksize=max(1, len(tasks) // (WORKERS * 20)))):
            out[r["key"]] = r["res"]
    print(f"  {label}: {len(tasks)} jobs in {time.time() - t0:.0f} s", flush=True)
    return out


# ------------------------------------------------------------------ helpers
def pairs(split: str) -> list[tuple[str, list[int]]]:
    if DRY:
        split = "val" if split == "test" else split
        ps = [(sc.sid, seeds[:2]) for sc, seeds in CAT.scenarios_for(split) if sc.sid in DRY_UNITS]
        return ps + [(sc.sid, seeds) for sc, seeds in CAT.scenarios_for(split) if sc.sid.startswith("W7-")][:2]
    return [(sc.sid, seeds) for sc, seeds in CAT.scenarios_for(split)]


def test_split() -> str:
    return "val" if DRY else "test"


def family(sid: str) -> str:
    return "W7" if sid.startswith("W7-") else CAT.by_id()[sid].family


def group_of(sid: str) -> str:
    """Analysis unit: a catalog scenario, or 'W7' for all random W7 instances."""
    return "W7" if sid.startswith("W7-") else sid


def guard_clean(paths: list[str]) -> str:
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=HERE, capture_output=True, text=True).stdout.strip()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit(f"refusing: uncommitted changes in {paths}:\n{dirty}")
    return head


def dump(path: Path, obj) -> None:
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as f:
            json.dump(obj, f, default=float)
    else:
        path.write_text(json.dumps(obj, indent=1, default=float) + "\n")


def load(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    return json.loads(path.read_text())


# ------------------------------------------------------------------ stage: val
def stage_val(root: str, out: Path) -> None:
    budget = {}
    val = pairs("val")
    print("manifests (train/val)", flush=True)
    man_tasks = [{"key": f"{sp}|{sid}", "sid": sid, "split": sp, "seeds": seeds} for sp in ("train", "val") for sid, seeds in pairs(sp)]
    mans = run_jobs(job_manifest, man_tasks, root, "manifests")
    print("fixed-rho grid on val", flush=True)
    tasks = [{"key": f"{sid}|{seed}|{rho}", "sid": sid, "split": "val", "seed": seed, "policy": ("fixed", rho), "detail": False}
             for sid, seeds in val for seed in seeds for rho in RHO_GRID]
    res = run_jobs(job_episode, tasks, root, "fixed grid")
    budget["fixed_rho"] = len(tasks)
    scores: dict[str, dict[float, float]] = {}
    for sid, seeds in val:
        g = group_of(sid)
        for rho in RHO_GRID:
            scores.setdefault(g, {}).setdefault(rho, [])
            scores[g][rho] += [res[f"{sid}|{seed}|{rho}"]["objective"] for seed in seeds]
    best = {}
    for g, by in scores.items():
        m = {rho: float(np.mean(v)) for rho, v in by.items()}
        scores[g] = m
        best[g] = max(m.items(), key=lambda kv: (round(kv[1], 9), -abs(kv[0] - 0.4)))[0]
    # weighted-fair weight = B's share of required demand on val traces (from manifests)
    wf = {}
    for sid, _ in val:
        comp = mans[f"val|{sid}"]["phase_composition_mean"]
        a = sum(ph["A"]["required_rps"] * (ph["t1"] - ph["t0"]) for ph in comp.values())
        b = sum(ph["B"]["required_rps"] * (ph["t1"] - ph["t0"]) for ph in comp.values())
        wf.setdefault(group_of(sid), []).append(b / (a + b) if a + b else 0.5)
    wf = {g: float(np.mean(v)) for g, v in wf.items()}
    print("adaptive knobs on val", flush=True)
    tasks = [{"key": f"ewma|{a}|{sid}|{seed}", "sid": sid, "split": "val", "seed": seed, "policy": ("ewma", a), "detail": False}
             for a in EWMA_ALPHAS for sid, seeds in val for seed in seeds]
    tasks += [{"key": f"demand|{a}|{h}|{sid}|{seed}", "sid": sid, "split": "val", "seed": seed, "policy": ("demand", a, h), "detail": False}
              for a, h in DEMAND_KNOBS for sid, seeds in val for seed in seeds]
    res2 = run_jobs(job_episode, tasks, root, "ewma/demand knobs")
    budget["adaptive_ewma"] = len(EWMA_ALPHAS) * sum(len(s) for _, s in val)
    budget["demand_heuristic"] = len(DEMAND_KNOBS) * sum(len(s) for _, s in val)

    def group_mean(prefix):
        per = {}
        for sid, seeds in val:
            per.setdefault(group_of(sid), []).append(np.mean([res2[f"{prefix}|{sid}|{s}"]["objective"] for s in seeds]))
        return float(np.mean([np.mean(v) for v in per.values()]))  # equal weight per analysis unit

    ewma_scores = {a: group_mean(f"ewma|{a}") for a in EWMA_ALPHAS}
    demand_scores = {f"{a}|{h}": group_mean(f"demand|{a}|{h}") for a, h in DEMAND_KNOBS}
    print("LinUCB: train on train split, select alpha on val", flush=True)
    order = [(sid, s) for s in CAT.SEEDS["train"][: 2 if DRY else None] for sid, _ in pairs("train") if not sid.startswith("W7-")]
    order += [(f"W7-train-s{s}", s) for s in CAT.SEEDS["train"][: 2 if DRY else None]]
    rng = np.random.default_rng(20261205)
    order = [order[i] for i in rng.permutation(len(order))]
    models = run_jobs(job_linucb, [{"key": a, "alpha": a, "order": order} for a in LINUCB_ALPHAS], root, "linucb train")
    budget["linucb_train"] = len(order) * len(LINUCB_ALPHAS)
    tasks = [{"key": f"lin|{a}|{sid}|{seed}", "sid": sid, "split": "val", "seed": seed, "policy": ("linucb", models[a]["model"]),
              "detail": False} for a in LINUCB_ALPHAS for sid, seeds in val for seed in seeds]
    res3 = run_jobs(job_episode, tasks, root, "linucb val")
    res2.update(res3)
    budget["linucb_val"] = len(tasks)
    lin_scores = {a: group_mean(f"lin|{a}") for a in LINUCB_ALPHAS}
    print("clairvoyant open-loop schedules (fit on val)", flush=True)
    cv = run_jobs(job_clairvoyant, [{"key": sid, "sid": sid, "seeds": seeds} for sid, seeds in val if not sid.startswith("W7-")],
                  root, "clairvoyant")
    budget["clairvoyant_val_episodes"] = int(sum(v["evals"] for v in cv.values()) * len(CAT.SEEDS["val"]))
    sel = {
        "best_fixed_rho": {g: best[g] for g in best},
        "fixed_rho_val_scores": {g: {str(k): v for k, v in m.items()} for g, m in scores.items()},
        "wf_share_b": wf,
        "ewma_alpha": max(ewma_scores, key=ewma_scores.get), "ewma_val_scores": ewma_scores,
        "demand_knobs": [float(x) for x in max(demand_scores, key=demand_scores.get).split("|")], "demand_val_scores": demand_scores,
        "linucb_alpha": max(lin_scores, key=lin_scores.get), "linucb_val_scores": lin_scores,
        "clairvoyant": cv,
        "tuning_budget_episodes": budget,
        "seeds": {"train": CAT.SEEDS["train"], "val": CAT.SEEDS["val"], "test": CAT.SEEDS["test"], "w7_test": CAT.W7_TEST_SEEDS},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "linucb_model.pkl").write_bytes(models[sel["linucb_alpha"]]["model"])
    sel["linucb_model_sha256"] = hashlib.sha256(models[sel["linucb_alpha"]]["model"]).hexdigest()
    sel["provenance"] = run_provenance(HERE, config=CONFIG, paper10=git_provenance(Path(root)), stage="val")
    dump(out / "selection.json", sel)
    dump(out / "manifests_train_val.json", mans)
    print(json.dumps({k: sel[k] for k in ("best_fixed_rho", "ewma_alpha", "demand_knobs", "linucb_alpha")}, indent=1))


# ------------------------------------------------------------------ stage: test
def deployable(sel: dict, g: str, lin_model: bytes) -> dict[str, tuple]:
    a, h = sel["demand_knobs"]
    return {
        "paper10_rho0.4": ("p10",),
        "best_fixed": ("fixed", sel["best_fixed_rho"][g]),
        "fifo": ("fifo",),
        "strict_priority": ("priority",),
        "weighted_fair": ("wf", sel["wf_share_b"][g]),
        "edf_best_rho": ("edf", sel["best_fixed_rho"][g]),
        "adaptive_ewma": ("ewma", sel["ewma_alpha"]),
        "linucb": ("linucb", lin_model),
        "demand_heuristic": ("demand", a, h),
    }


def stage_test(root: str, sel_dir: Path, out: Path) -> None:
    if DRY:
        head = "dry-run"
    else:
        head = guard_clean(["src", "scripts", "configs", "docs/P1_5_PROTOCOL.md", str(sel_dir)])
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(sel_dir / "selection.json")], cwd=HERE,
                                 capture_output=True).returncode
        if tracked != 0:
            sys.exit("selection.json must be committed before test evaluation")
    sel = load(sel_dir / "selection.json")
    lin = (sel_dir / "linucb_model.pkl").read_bytes()
    if hashlib.sha256(lin).hexdigest() != sel["linucb_model_sha256"]:
        sys.exit("LinUCB model does not match the committed selection")
    test = pairs("test")
    tsplit = test_split()
    out.mkdir(parents=True, exist_ok=True)
    print("test manifests", flush=True)
    mans = run_jobs(job_manifest, [{"key": f"test|{sid}", "sid": sid, "split": tsplit, "seeds": seeds} for sid, seeds in test],
                    root, "manifests")
    dump(out / "manifests_test.json", mans)
    results: dict = {}
    for pool_name in ("full", "observed_only"):
        print(f"policies, pool={pool_name}", flush=True)
        tasks = []
        for sid, seeds in test:
            g = group_of(sid)
            pols = {f"fixed_{r:.1f}": ("fixed", r) for r in RHO_GRID}
            pols["fixed_1.0_boundary"] = ("fixed", RHO_BOUNDARY)
            pols.update(deployable(sel, g, lin))
            if g in sel["clairvoyant"]:
                pols["clairvoyant"] = ("schedule", sel["clairvoyant"][g]["schedule"], EPOCH_S, "clairvoyant")
            for seed in seeds:
                for name, d in pols.items():
                    tasks.append({"key": f"{pool_name}|v1|e2fit|{sid}|{seed}|{name}", "sid": sid, "split": tsplit, "seed": seed,
                                  "pool": pool_name, "policy": d, "detail": pool_name == "full"})
        results.update(run_jobs(job_episode, tasks, root, f"policies {pool_name}"))
        print(f"oracle, pool={pool_name}", flush=True)
        otasks = [{"key": f"{pool_name}|{sid}|{seed}", "sid": sid, "split": tsplit, "seed": seed, "pool": pool_name,
                   "fine": pool_name == "full"} for sid, seeds in test for seed in seeds]
        orc = run_jobs(job_oracle, otasks, root, f"oracle {pool_name}")
        dump(out / f"oracle_{pool_name}.json.gz", orc)
        if pool_name == "full":
            oracle_full = orc
    print("sensitivity (full pool): verdict imputation and service model", flush=True)
    tasks = []
    for verdict, service in (("v2q", "e2fit"), ("none", "e2fit"), ("block", "e2fit"), ("v1", "v2mix")):
        for sid, seeds in test:
            g = group_of(sid)
            pols = {f"fixed_{r:.1f}": ("fixed", r) for r in RHO_GRID}
            pols.update({k: v for k, v in deployable(sel, g, lin).items() if k in ("adaptive_ewma", "linucb", "demand_heuristic")})
            if g in sel["clairvoyant"]:
                pols["clairvoyant"] = ("schedule", sel["clairvoyant"][g]["schedule"], EPOCH_S, "clairvoyant")
            for seed in seeds:
                pols_s = dict(pols)
                pols_s["oracle_schedule"] = ("schedule", oracle_full[f"full|{sid}|{seed}"]["schedule"], EPOCH_S, "oracle_schedule")
                for name, d in pols_s.items():
                    tasks.append({"key": f"full|{verdict}|{service}|{sid}|{seed}|{name}", "sid": sid, "split": tsplit, "seed": seed,
                                  "pool": "full", "verdict": verdict, "service": service, "policy": d, "detail": False})
    results.update(run_jobs(job_episode, tasks, root, "sensitivity"))
    dump(out / "episodes.json.gz", results)
    prov = run_provenance(HERE, config=CONFIG, paper10=git_provenance(Path(root)), stage="test", code_commit_at_start=head,
                          selection_sha256=hashlib.sha256((sel_dir / "selection.json").read_bytes()).hexdigest())
    dump(out / "provenance.json", prov)


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper10", default=os.environ.get("SAFERL_PAPER10_ROOT", str(DEFAULT_ROOT)))
    ap.add_argument("--stage", choices=("val", "test", "analyze"), required=True)
    ap.add_argument("--selection")
    ap.add_argument("--test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry", action="store_true", help="pipeline check on val traces only; never touches test traces")
    args = ap.parse_args()
    global DRY
    DRY = args.dry
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"refusing to overwrite {out}; pass a new --out")
    t0 = time.time()
    if args.stage == "val":
        stage_val(args.paper10, out)
    elif args.stage == "test":
        stage_test(args.paper10, Path(args.selection), out)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from p15_analysis import analyze  # scripts/p15_analysis.py

        analyze(Path(args.selection), Path(args.test), out)
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()

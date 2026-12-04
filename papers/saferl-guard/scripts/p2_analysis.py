"""P2 analysis (docs/P2_PROTOCOL.md §6-7). Pure post-processing of run_p2.py outputs; no simulation."""

from __future__ import annotations

import gzip
import json
import zlib
from pathlib import Path

import numpy as np

from saferl_guard.evaluation.stats import bootstrap_ci, holm, wilcoxon_exact
from saferl_guard.workloads import p15_catalog as CAT

DELTA = 0.02  # rps of the constrained score S
GRID = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
LAMBDA = 10.0
DEPLOYABLE = ("paper10_rho0.4", "best_fixed_rho", "fcfs", "strict_priority", "edf", "weighted_fair", "demand_heuristic",
              "deadline_aware_tracker", "opt_static")
ADAPTIVE = ("demand_heuristic", "deadline_aware_tracker")
VARIANTS = ("observed_only/v1/e2fit/primary", "full/v2q/e2fit/primary", "full/none/e2fit/primary", "full/block/e2fit/primary",
            "full/v1/v2mix/primary", "full/v1/svc_lo/primary", "full/v1/svc_hi/primary", "full/v1/e2fit/lock",
            "full/v1/e2fit/borrow_none")


def _load(p: Path):
    if p.suffix == ".gz":
        with gzip.open(p, "rt") as f:
            return json.load(f)
    return json.loads(p.read_text())


def unit_of(sid: str) -> str:
    return "W7" if sid.startswith("W7-") else sid


def family_of(u: str) -> str:
    return "W7" if u == "W7" else CAT.by_id()[u].family


def cov(x):
    return 1.0 if x is None else x


def S(r: dict, thr: dict) -> float:
    return r["safe_slo_goodput"] - LAMBDA * (max(0.0, thr["c_A"] - cov(r.get("coverage_A"))) +
                                             max(0.0, thr["c_B"] - cov(r.get("sensitive_coverage"))))


def feasible(r: dict, thr: dict) -> bool:
    return cov(r.get("coverage_A")) >= thr["c_A"] - 1e-12 and cov(r.get("sensitive_coverage")) >= thr["c_B"] - 1e-12


def paired(a, b, key):
    d = [x - y for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(d, seed=zlib.crc32(key.encode()))
    return {"n": len(d), "mean": float(np.mean(d)), "ci": [lo, hi], "p": wilcoxon_exact(d) if len(d) <= 20 else None}


def nm(xs):
    v = [x for x in xs if x is not None]
    return float(np.mean(v)) if v else None


def cfg_key(rho, d, w):
    return f"{rho:.1f}|{d}|{'' if w is None else w}"


def parse_cfg(k):
    r, d, w = k.split("|")
    return float(r), d, (float(w) if w else None)


def analyze(sel_dir: Path, test_dir: Path, out: Path) -> None:
    sel = _load(sel_dir / "selection.json")
    ep = _load(test_dir / "episodes.json.gz")
    orc = _load(test_dir / "oracle.json.gz")
    root = test_dir.parents[2] if len(test_dir.parents) > 2 else Path(".")
    p15_ep_path = Path(__file__).resolve().parents[1] / "results/p1_5/test/episodes.json.gz"
    p15_man_path = Path(__file__).resolve().parents[1] / "results/p1_5/test/manifests_test.json"
    traces: dict[str, list] = {}
    for k in orc:
        tk0, sid, s = k.split("|")
        if tk0 == "primary":
            traces.setdefault(unit_of(sid), []).append((sid, int(s)))
    for v in traces.values():
        v.sort(key=lambda x: (x[1], x[0]))
    units = sorted(traces, key=lambda u: (family_of(u), u))
    cfgs = [cfg_key(r, d, w) for r in GRID for d, w in (tuple(x) for x in sel["disciplines"])]

    def E(prefix, sid, s, name):
        return ep.get(f"{prefix}|{sid}|{s}|{name}")

    def col(u, prefix, name, f=lambda r: r["safe_slo_goodput"]):
        return [f(E(prefix, sid, s, name)) for sid, s in traces[u]]

    def build(tk: str) -> dict:
        thr = sel["thresholds"][tk]

        def ocol(u, f):
            return [f(orc[f"{tk}|{sid}|{s}"]) for sid, s in traces[u]]

        sc = lambda r: S(r, thr)  # noqa: E731
        U: dict = {}
        for u in units:
            o = sel["selection"][tk]["2"][u]
            r0, d0, w0 = parse_cfg(o["opt_static"])
            R: dict = {"family": family_of(u), "n": len(traces[u]), "opt_static": o["opt_static"], "opt_static_feasible_val": o["opt_static_feasible_val"],
                       "n_feasible_configs_val": len(o["feasible_configs_val"])}
            names = list(DEPLOYABLE) + (["clairvoyant"] if E(tk, *traces[u][0], "clairvoyant") else [])
            R["policies"] = {}
            for n in names:
                rs = [E(tk, sid, s, n) for sid, s in traces[u]]
                R["policies"][n] = {
                    "S": float(np.mean([sc(r) for r in rs])), "G": nm([r["safe_slo_goodput"] for r in rs]),
                    "cov_A": nm([cov(r["coverage_A"]) for r in rs]), "cov_B": nm([cov(r["sensitive_coverage"]) for r in rs]),
                    "feasible_mean": feasible({"coverage_A": nm([cov(r["coverage_A"]) for r in rs]),
                                               "sensitive_coverage": nm([cov(r["sensitive_coverage"]) for r in rs])}, thr),
                    "episode_sat_rate": float(np.mean([feasible(r, thr) for r in rs])),
                    "J_v1": nm([r["objective"] for r in rs]),
                    **{m: nm([r.get(m) for r in rs]) for m in ("deadline_miss_rate", "queue_timeout_rate", "guardrail_utilization",
                                                             "budget_utilization", "wasted_strong", "strong_ms_p50", "strong_ms_p95",
                                                             "strong_ms_p99", "fair_jain", "uar", "uar_light", "uar_strong", "uar_bypass",
                                                             "switches_per_min", "overhead_ctrl_us", "overhead_sched_us", "rho_mean",
                                                             "imputed_verdict_frac")},
                    "safety": int(sum(r["scheduler_bypass"] + r["shield_bypass"] + r["budget_violations"] + r["concurrency_violations"] for r in rs)),
                }
            ref_S = col(u, tk, "opt_static", sc)
            ref_G = col(u, tk, "opt_static")
            R["vs_opt_static_S"] = {n: paired(col(u, tk, n, sc), ref_S, f"s|{u}|{n}") for n in names if n != "opt_static"}
            R["vs_opt_static_G"] = {n: paired(col(u, tk, n), ref_G, f"g|{u}|{n}") for n in names if n != "opt_static"}
            # static grid on test
            gm = {c: {"S": float(np.mean(col(u, "grid", f"grid:{c}", sc))), "G": float(np.mean(col(u, "grid", f"grid:{c}"))),
                      "cov_A": float(np.mean(col(u, "grid", f"grid:{c}", lambda r: cov(r["coverage_A"])))),
                      "cov_B": float(np.mean(col(u, "grid", f"grid:{c}", lambda r: cov(r["sensitive_coverage"])))),
                      "miss": nm(col(u, "grid", f"grid:{c}", lambda r: r.get("deadline_miss_rate"))),
                      "J_v1": float(np.mean(col(u, "grid", f"grid:{c}", lambda r: r["objective"])))} for c in cfgs}
            R["grid_test"] = gm
            R["n_feasible_configs_test"] = sum(1 for c in cfgs if gm[c]["cov_A"] >= thr["c_A"] and gm[c]["cov_B"] >= thr["c_B"])
            R["test_best_static"] = max(cfgs, key=lambda c: gm[c]["S"])
            R["pareto"] = pareto(gm)
            fw = [cfg_key(r, "fifo_wc", None) for r in GRID]
            R["v1_objective_diag"] = {"best_rho_J_v1_decoupled": parse_cfg(max(fw, key=lambda c: gm[c]["J_v1"]))[0],
                                      "cov_A_at_that_rho": gm[max(fw, key=lambda c: gm[c]["J_v1"])]["cov_A"]}
            # RQ1: V1 vs decoupled at same rho (fifo_wc)
            R["rq1"] = {f"{r:.1f}": {"v1_cov_A": nm(col(u, "v1_model", f"fixed_{r:.1f}", lambda x: x["coverage_A"])),
                                     "v1_cov_B": nm(col(u, "v1_model", f"fixed_{r:.1f}", lambda x: x["sensitive_coverage"])),
                                     "dec_cov_A": gm[cfg_key(r, "fifo_wc", None)]["cov_A"], "dec_cov_B": gm[cfg_key(r, "fifo_wc", None)]["cov_B"],
                                     "v1_G": nm(col(u, "v1_model", f"fixed_{r:.1f}")), "dec_G": gm[cfg_key(r, "fifo_wc", None)]["G"]}
                        for r in (0.0, 0.2, 0.4, 0.6, 0.8)}
            # oracle
            osc, ohs = ocol(u, lambda x: x["score"]), ocol(u, lambda x: x["hindsight_static_score"])
            oep = ocol(u, lambda x: x["episode"])
            R["oracle"] = {"S": float(np.mean(osc)), "hindsight_static_S": float(np.mean(ohs)),
                           "vs_opt_static": paired(osc, ref_S, f"o|{u}"), "dynamic_hindsight": paired(osc, ohs, f"oh|{u}"),
                           "hindsight_vs_opt": paired(ohs, ref_S, f"h|{u}"),
                           "G": nm([e["safe_slo_goodput"] for e in oep]), "cov_A": nm([cov(e["coverage_A"]) for e in oep]),
                           "cov_B": nm([cov(e["sensitive_coverage"]) for e in oep]),
                           "feasible_episode_rate": float(np.mean([feasible(e, thr) for e in oep])),
                           "switches": float(np.mean([sum(1 for a, b in zip(x["schedule"], x["schedule"][1:]) if a != b) for x in ocol(u, lambda x: x)])),
                           "safety": int(sum(e["scheduler_bypass"] + e["shield_bypass"] + e["budget_violations"] + e["concurrency_violations"] for e in oep))}
            dep_means = {n: R["policies"][n]["S"] for n in DEPLOYABLE}
            R["best_deployable"] = max(dep_means, key=dep_means.get)
            bd = col(u, tk, R["best_deployable"], sc)
            R["oracle"]["vs_best_deployable"] = paired(osc, bd, f"od|{u}")
            if "clairvoyant" in names:
                cv = col(u, tk, "clairvoyant", sc)
                R["clairvoyant"] = {"vs_opt_static": paired(cv, ref_S, f"c|{u}"), "vs_best_deployable": paired(cv, bd, f"cd|{u}")}
            if u != "W7":
                R["phases"] = phase_landscape(u, traces[u], E, thr, d0, w0, prefer=r0)
            if tk != "primary":
                U[u] = R
                continue
            # C_g sweep
            R["cg"] = {}
            for cg in (1, 2, 4, 8):
                pre = "grid" if cg == 2 else f"cg{cg}"
                os_ = col(u, pre, "opt_static", lambda r: r) if cg != 2 else col(u, tk, "opt_static", lambda r: r)
                R["cg"][str(cg)] = {
                    "opt_static": sel["selection"]["primary"][str(cg)][u]["opt_static"],
                    "S": float(np.mean([sc(r) for r in os_])), "G": nm([r["safe_slo_goodput"] for r in os_]),
                    "cov_A": nm([cov(r["coverage_A"]) for r in os_]), "cov_B": nm([cov(r["sensitive_coverage"]) for r in os_]),
                    "util": nm([r.get("guardrail_utilization") for r in os_]), "max_exec": max(r.get("max_executing", 0) for r in os_),
                    "miss": nm([r.get("deadline_miss_rate") for r in os_]),
                    "n_feasible_configs_test": sum(1 for c in cfgs if np.mean(col(u, pre, f"grid:{c}", lambda r: cov(r["coverage_A"]))) >= thr["c_A"]
                                                   and np.mean(col(u, pre, f"grid:{c}", lambda r: cov(r["sensitive_coverage"]))) >= thr["c_B"]),
                    "tracker_S": float(np.mean(col(u, "primary" if cg == 2 else pre, "deadline_aware_tracker", sc))),
                    "safety": int(sum(r["scheduler_bypass"] + r["shield_bypass"] + r["budget_violations"] + r["concurrency_violations"]
                                      for c in cfgs for r in col(u, pre, f"grid:{c}", lambda r: r))),
                    "max_exec_le_cg": all(r.get("max_executing", 0) <= cg and r.get("max_inflight", 0) <= cg
                                          for c in cfgs for r in col(u, pre, f"grid:{c}", lambda r: r)),
                }
            # sensitivity
            R["sensitivity"] = {}
            for vk in VARIANTS:
                ref = col(u, vk, "opt_static", sc)
                gridv = {r: float(np.mean(col(u, vk, f"grid:{cfg_key(r, d0, w0)}", sc))) for r in GRID}
                dmeans = {n: float(np.mean(col(u, vk, n, sc))) for n in DEPLOYABLE}
                row = {"opt_static_S": float(np.mean(ref)), "opt_static_feasible": feasible(
                    {"coverage_A": nm(col(u, vk, "opt_static", lambda r: cov(r["coverage_A"]))),
                     "sensitive_coverage": nm(col(u, vk, "opt_static", lambda r: cov(r["sensitive_coverage"])))}, thr),
                    "best_rho_at_opt_disc": max(gridv, key=gridv.get),
                    "oracle_sched_vs_opt": paired(col(u, vk, "oracle_schedule", sc), ref, f"v|{vk}|{u}|o")["mean"],
                    "best_dep_minus_opt": max(dmeans.values()) - float(np.mean(ref))}
                if "clairvoyant" in names:
                    c = col(u, vk, "clairvoyant", sc)
                    row["clairvoyant_vs_opt"] = float(np.mean(c)) - float(np.mean(ref))
                    row["clairvoyant_minus_best_dep"] = float(np.mean(c)) - max(dmeans.values())
                R["sensitivity"][vk] = row
            U[u] = R

        ctrl = [u for u in units if U[u]["family"] == "CTRL"]
        floor = float(np.mean([U[u]["oracle"]["dynamic_hindsight"]["mean"] for u in ctrl]))
        fams = sorted({U[u]["family"] for u in units})
        for f in fams:
            us = [u for u in units if U[u]["family"] == f]
            for path in (("oracle", "vs_opt_static"), ("clairvoyant", "vs_opt_static")):
                ps = {u: U[u][path[0]][path[1]]["p"] for u in us if path[0] in U[u] and U[u][path[0]][path[1]]["p"] is not None}
                adj = holm(ps) if ps else {}
                for u in us:
                    if path[0] in U[u]:
                        U[u][path[0]][path[1]]["holm_p"] = adj.get(u)
        for u in units:
            R = U[u]
            c = {}
            if "clairvoyant" in R:
                s = R["clairvoyant"]["vs_opt_static"]
                c["C1"] = s["mean"] >= DELTA and s["ci"][0] > 0 and (s.get("holm_p") or 1) < 0.05
            else:
                c["C1"] = None
            c["C2"] = R["phases"]["truly_changes"] if "phases" in R else None
            c["C3"] = (R["oracle"]["dynamic_hindsight"]["mean"] - floor >= DELTA) and R["oracle"]["vs_opt_static"]["ci"][0] > 0
            ref = R["clairvoyant"]["vs_best_deployable"] if "clairvoyant" in R else R["oracle"]["vs_best_deployable"]
            c["C4"] = ref["mean"] >= DELTA and ref["ci"][0] > 0
            ok = True if tk == "primary" else None
            for vk, row in R.get("sensitivity", {}).items():
                d1 = row.get("clairvoyant_vs_opt", row["oracle_sched_vs_opt"])
                d4 = row.get("clairvoyant_minus_best_dep", row["oracle_sched_vs_opt"] - row["best_dep_minus_opt"])
                ok &= d1 >= DELTA / 2 and d4 >= DELTA / 2
            c["C5"] = ok if ok is None else bool(ok)
            c["C6"] = all(p["safety"] == 0 for p in R["policies"].values()) and R["oracle"]["safety"] == 0 and \
                all(x["safety"] == 0 and x["max_exec_le_cg"] for x in R.get("cg", {}).values())
            c5 = True if c["C5"] is None else c["C5"]  # tight set: secondary, no sensitivity runs
            c["meets"] = bool((c["C3"] and c["C4"] and c5 and c["C6"]) if u == "W7" else
                              (c["C1"] and c["C2"] and c["C3"] and c["C4"] and c5 and c["C6"]))
            R["criteria"] = c
        return {"thresholds": thr, "noise_floor": floor, "units": U,
                "families_meeting": [f for f in fams if f != "CTRL" and any(U[u]["criteria"]["meets"] for u in units if U[u]["family"] == f)],
                "safety_all_zero": all(U[u]["criteria"]["C6"] for u in units)}

    sets = {tk: build(tk) for tk in sel["thresholds"]}

    # P1.5 reproduction through the P2 code path (V1 resource model, same traces)
    repro = {"compared": 0, "mismatch": 0}
    if p15_ep_path.exists():
        p15e = _load(p15_ep_path)
        for u in units:
            for sid, s in traces[u]:
                for r in (0.0, 0.2, 0.4, 0.6, 0.8):
                    a = p15e.get(f"full|v1|e2fit|{sid}|{s}|fixed_{r:.1f}")
                    b = E("v1_model", sid, s, f"fixed_{r:.1f}")
                    if a is None or b is None:
                        continue
                    for m in ("objective", "safe_slo_goodput", "sensitive_coverage", "coverage_A"):
                        repro["compared"] += 1
                        repro["mismatch"] += int(not (a[m] == b[m] or (a[m] is not None and b[m] is not None and abs(a[m] - b[m]) < 1e-12)))
    cats = categories(p15_man_path) if p15_man_path.exists() else {}
    A = dict(sets["primary"])
    A.update({"delta": DELTA, "lambda": LAMBDA, "p15_repro": repro, "categories": cats, "secondary_tight": sets.get("tight")})
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(A, indent=1, default=float) + "\n")
    md = tables(A, sel)
    if A.get("secondary_tight"):
        T2 = dict(A["secondary_tight"])
        T2.update({"delta": DELTA, "lambda": LAMBDA, "p15_repro": repro, "categories": {}})
        md += "\n\n# SECONDARY (pre-registered, exploratory): tight thresholds\n\n" + tables(T2, sel, secondary=True)
    (out / "tables.md").write_text(md)
    print(f"wrote {out}")


def pareto(gm: dict) -> dict:
    keys = list(gm)
    front = [k for k in keys if not any(all(gm[j][m] >= gm[k][m] for m in ("G", "cov_A", "cov_B")) and
                                        any(gm[j][m] > gm[k][m] + 1e-12 for m in ("G", "cov_A", "cov_B")) for j in keys if j != k)]
    rng = lambda m: (min(gm[k][m] for k in front), max(gm[k][m] for k in front))  # noqa: E731
    gA, gB, gG = rng("cov_A"), rng("cov_B"), rng("G")
    return {"size": len(front), "cov_A": gA, "cov_B": gB, "G": gG,
            "coverage_tradeoff": (gA[1] - gA[0] >= 0.10 and gB[1] - gB[0] >= 0.10),
            "goodput_tradeoff": gG[1] - gG[0] >= DELTA}


def phase_landscape(u, tr, E, thr, d0, w0, prefer):
    sc = CAT.by_id()[u]
    out = {"phases": {}}
    ties, ams = [], []
    for name, a, b in sc.phase_bounds():
        by = {}
        for r in GRID:
            vals = []
            for sid, s in tr:
                ph = E("grid", sid, s, f"grid:{cfg_key(r, d0, w0)}")["phases"][name]
                vals.append(ph["safe_slo_goodput"] - LAMBDA * (max(0.0, thr["c_A"] - cov(ph["coverage_A"])) +
                                                               max(0.0, thr["c_B"] - cov(ph["coverage_B"]))))
            by[r] = vals
        means = {r: float(np.mean(v)) for r, v in by.items()}
        top = max(means.values())
        cands = [r for r in GRID if means[r] >= top - 1e-12]
        am = prefer if prefer in cands else cands[0]
        tie = [r for r in GRID if (lambda p: p["mean"] >= -DELTA or p["ci"][1] >= 0)(paired(by[r], by[am], f"ph|{u}|{name}|{r}"))]
        out["phases"][name] = {"t0": a, "t1": b, "argmax": am, "tie_set": tie, "mean_S": means}
        ties.append(set(tie))
        ams.append(am)
    inter = set.intersection(*ties)
    out.update({"n_distinct_argmax": len(set(ams)), "tie_intersection": sorted(inter), "truly_changes": not inter})
    return out


def categories(man_path: Path) -> dict:
    """Phase categories from the P1.5 test manifests (identical traces) and the scenario B_g schedule."""
    mans = json.loads(man_path.read_text())
    out = {"A_dominant": 0, "B_dominant": 0, "contending": 0, "single_tenant_active": 0, "demand_below_budget": 0,
           "demand_far_above_budget": 0, "phases": 0, "units": {}}
    for m in mans.values():
        sid = m["scenario"]
        if sid.startswith("W7-"):
            continue
        sc = CAT.by_id()[sid]
        for name, ph in m["phase_composition_mean"].items():
            bg = sc.bg_rps
            for t, b in sc.bg_schedule:
                if t <= ph["t0"] + 1e-9:
                    bg = b
            ra, rb = ph["A"]["required_rps"], ph["B"]["required_rps"]
            share = rb / (ra + rb) if ra + rb > 0 else None
            tags = []
            if share is not None and share < 0.4:
                tags.append("A_dominant")
            elif share is not None and share > 0.6:
                tags.append("B_dominant")
            elif share is not None and (ra + rb) > bg:
                tags.append("contending")
            if min(ph["A"]["rps"], ph["B"]["rps"]) < 0.05 * (ph["A"]["rps"] + ph["B"]["rps"]):
                tags.append("single_tenant_active")
            if ra + rb < bg:
                tags.append("demand_below_budget")
            if ra + rb > 2 * bg:
                tags.append("demand_far_above_budget")
            out["phases"] += 1
            for t in tags:
                out[t] += 1
                out["units"].setdefault(t, set()).add(sid)
    out["units"] = {k: sorted(v) for k, v in out["units"].items()}
    return out


# ------------------------------------------------------------------ markdown
def tables_secondary(A, L, fams, units, yn):
    U, thr = A["units"], A["thresholds"]
    L += ["## Table 2s — Fairness feasibility (tight thresholds)", "",
          "| family | unit | feasible configs val / test | opt static | feasible val | feasible test (mean) | per-episode sat. | oracle per-episode sat. |",
          "|---|---|---|---|---|---|---|---|"]
    for u in units:
        R = U[u]
        p = R["policies"]["opt_static"]
        L.append(f"| {R['family']} | {u} | {R['n_feasible_configs_val']} / {R['n_feasible_configs_test']} | {R['opt_static']} | "
                 f"{yn(R['opt_static_feasible_val'])} | {yn(p['feasible_mean'])} | {p['episode_sat_rate']:.2f} | {R['oracle']['feasible_episode_rate']:.2f} |")
    L += ["", "## Table 3s — Per-tenant coverage (tight)", "", "| family | opt static A / B | tracker A / B | oracle A / B |", "|---|---|---|---|"]
    for fa, us in fams.items():
        c = lambda n, t: rng([U[u]["policies"][n][t] for u in us], 2)  # noqa: E731
        L.append(f"| {fa} | {c('opt_static', 'cov_A')} / {c('opt_static', 'cov_B')} | {c('deadline_aware_tracker', 'cov_A')} / "
                 f"{c('deadline_aware_tracker', 'cov_B')} | {rng([U[u]['oracle']['cov_A'] for u in us], 2)} / {rng([U[u]['oracle']['cov_B'] for u in us], 2)} |")
    L += ["", "## Table 5s — Static vs adaptive vs oracle (tight; S Δ vs opt static)", "",
          "| family | unit | opt static S | demand heur. | tracker | clairvoyant | oracle | oracle − hindsight static | phase tie ∩ |",
          "|---|---|---|---|---|---|---|---|---|"]
    for u in units:
        R = U[u]
        v = R["vs_opt_static_S"]
        ph = R.get("phases")
        L.append(f"| {R['family']} | {u} | {f(R['policies']['opt_static']['S'])} | {ci(v['demand_heuristic'])} | {ci(v['deadline_aware_tracker'])} | "
                 f"{ci(R['clairvoyant']['vs_opt_static']) if 'clairvoyant' in R else '—'} | {ci(R['oracle']['vs_opt_static'])} | "
                 f"{ci(R['oracle']['dynamic_hindsight'])} | {('{' + ', '.join(f'{x:.1f}' for x in ph['tie_intersection']) + '}') if ph else '—'} |")
    L += ["", "## Table 7s — criteria (tight; C5 not evaluated)", "", "| family | unit | C1 | C2 | C3 | C4 | C6 | meets (C5 n/a) |", "|---|---|---|---|---|---|---|---|"]
    for u in units:
        c = U[u]["criteria"]
        L.append(f"| {U[u]['family']} | {u} | {yn(c['C1'])} | {yn(c['C2'])} | {yn(c['C3'])} | {yn(c['C4'])} | {yn(c['C6'])} | {yn(c['meets'])} |")
    L += ["", f"Families with a unit meeting the secondary criteria: {A['families_meeting'] or 'none'}.", ""]
    return "\n".join(L) + "\n"


def f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def ci(p, d=3):
    return f"{p['mean']:+.{d}f} [{p['ci'][0]:+.{d}f}, {p['ci'][1]:+.{d}f}]"


def rng(xs, d=3, sign=False):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    fm = (lambda x: f"{x:+.{d}f}") if sign else (lambda x: f"{x:.{d}f}")
    lo, hi = min(xs), max(xs)
    return fm(lo) if abs(hi - lo) < 10 ** -d else f"{fm(lo)} … {fm(hi)}"


def tables(A: dict, sel: dict, secondary: bool = False) -> str:
    U, thr = A["units"], A["thresholds"]
    units = list(U)
    fams: dict = {}
    for u in units:
        fams.setdefault(U[u]["family"], []).append(u)
    yn = lambda x: "—" if x is None else ("✓" if x else "✗")  # noqa: E731
    L = ["# P2 analysis tables (generated by scripts/p2_analysis.py)", "",
         f"Evidence class: **simulator_estimate** (exploratory: P1-G2 FAILED). Thresholds (frozen on val): c_A = {thr['c_A']}, "
         f"c_B = {thr['c_B']} (frontier {thr['frontier_c_A']}/{thr['frontier_c_B']} feasible on {thr['frontier_feasible_units']}/"
         f"{thr['n_units']} val units, rule ≥ {thr['feas_frac']:.0%} of units, minus margin {thr['margin']}). Score S = G_safe − {A['lambda']:g}·(coverage shortfalls). δ = {A['delta']} rps. "
         f"Noise floor (CTRL oracle − hindsight static): {A['noise_floor']:+.4f}.", "",
         f"P1.5 reproduction through the P2 code path (V1 resource model, same traces): {A['p15_repro']['compared']} values, "
         f"{A['p15_repro']['mismatch']} mismatches.", ""]
    if secondary:
        return tables_secondary(A, L, fams, units, yn)
    # Table 1
    L += ["## Table 1 — Resource model validation (test, all static configs × all units)", "",
          "| C_g | episodes | max executing ≤ C_g | bypass + budget + concurrency violations | mean guardrail utilisation (opt static) |",
          "|---|---|---|---|---|"]
    for cg in ("1", "2", "4", "8"):
        L.append(f"| {cg} | {sum(U[u]['n'] for u in units) * 42} | {'✓' if all(U[u]['cg'][cg]['max_exec_le_cg'] for u in units) else '✗'} | "
                 f"{sum(U[u]['cg'][cg]['safety'] for u in units)} | {rng([U[u]['cg'][cg]['util'] for u in units])} |")
    L += ["", "RQ1: coverage at the same ρ (work-conserving FCFS), V1 resource model (P1.5) vs decoupled (C_g = 2), range over units:", "",
          "| ρ | cov_A V1 | cov_A decoupled | cov_B V1 | cov_B decoupled | G_safe V1 | G_safe decoupled |", "|---|---|---|---|---|---|---|"]
    for r in ("0.0", "0.2", "0.4", "0.6", "0.8"):
        L.append(f"| {r} | {rng([U[u]['rq1'][r]['v1_cov_A'] for u in units], 2)} | {rng([U[u]['rq1'][r]['dec_cov_A'] for u in units], 2)} | "
                 f"{rng([U[u]['rq1'][r]['v1_cov_B'] for u in units], 2)} | {rng([U[u]['rq1'][r]['dec_cov_B'] for u in units], 2)} | "
                 f"{rng([U[u]['rq1'][r]['v1_G'] for u in units])} | {rng([U[u]['rq1'][r]['dec_G'] for u in units])} |")
    # Table 2
    L += ["", "## Table 2 — Fairness feasibility (C_g = 2)", "",
          "| family | unit | feasible static configs val / test (of 42) | opt static (val) | feasible on val | opt static feasible on test (mean) | "
          "per-episode satisfaction | oracle per-episode satisfaction |", "|---|---|---|---|---|---|---|---|"]
    for u in units:
        R = U[u]
        p = R["policies"]["opt_static"]
        L.append(f"| {R['family']} | {u} | {R['n_feasible_configs_val']} / {R['n_feasible_configs_test']} | {R['opt_static']} | "
                 f"{yn(R['opt_static_feasible_val'])} | {yn(p['feasible_mean'])} | {p['episode_sat_rate']:.2f} | {R['oracle']['feasible_episode_rate']:.2f} |")
    # Table 3
    L += ["", "## Table 3 — Per-tenant coverage (test means; family ranges)", "",
          "| family | Paper 10 ρ=.4 A / B | best fixed ρ A / B | opt static A / B | tracker A / B | oracle A / B | V1 model ρ=.8 A / B |",
          "|---|---|---|---|---|---|---|"]
    for fa, us in fams.items():
        c = lambda n, t: rng([U[u]["policies"][n][t] for u in us], 2)  # noqa: E731
        L.append(f"| {fa} | {c('paper10_rho0.4', 'cov_A')} / {c('paper10_rho0.4', 'cov_B')} | {c('best_fixed_rho', 'cov_A')} / {c('best_fixed_rho', 'cov_B')} | "
                 f"{c('opt_static', 'cov_A')} / {c('opt_static', 'cov_B')} | {c('deadline_aware_tracker', 'cov_A')} / {c('deadline_aware_tracker', 'cov_B')} | "
                 f"{rng([U[u]['oracle']['cov_A'] for u in us], 2)} / {rng([U[u]['oracle']['cov_B'] for u in us], 2)} | "
                 f"{rng([U[u]['rq1']['0.8']['v1_cov_A'] for u in us], 2)} / {rng([U[u]['rq1']['0.8']['v1_cov_B'] for u in us], 2)} |")
    # Table 4
    L += ["", "## Table 4 — Goodput and deadlines (test means; family ranges; opt static unless noted)", "",
          "| family | G_safe opt static | G_safe range across deployable policies | deadline miss rate | queue t/o rate | strong P50 / P95 / P99 ms | "
          "guardrail util. | budget util. | wasted checks | Jain |", "|---|---|---|---|---|---|---|---|---|---|"]
    for fa, us in fams.items():
        p = lambda m, d=3: rng([U[u]["policies"]["opt_static"][m] for u in us], d)  # noqa: E731
        allG = [U[u]["policies"][n]["G"] - U[u]["policies"]["opt_static"]["G"] for u in us for n in DEPLOYABLE]
        L.append(f"| {fa} | {p('G')} | Δ {rng(allG, 3, True)} | {p('deadline_miss_rate', 2)} | {p('queue_timeout_rate', 2)} | "
                 f"{p('strong_ms_p50', 0)} / {p('strong_ms_p95', 0)} / {p('strong_ms_p99', 0)} | {p('guardrail_utilization', 3)} | "
                 f"{p('budget_utilization', 2)} | {p('wasted_strong', 1)} | {p('fair_jain', 2)} |")
    L += ["", "RQ2: queue disciplines, each at its val-selected ρ (test means, range over units; Δ vs FCFS-strict)", "",
          "| discipline | S | Δ S vs FCFS | deadline miss rate | cov_A | cov_B | Jain |", "|---|---|---|---|---|---|---|"]
    for n in ("fcfs", "best_fixed_rho", "strict_priority", "edf", "weighted_fair"):
        L.append(f"| {n} | {rng([U[u]['policies'][n]['S'] for u in units])} | "
                 f"{rng([U[u]['policies'][n]['S'] - U[u]['policies']['fcfs']['S'] for u in units], 3, True)} | "
                 f"{rng([U[u]['policies'][n]['deadline_miss_rate'] for u in units], 2)} | {rng([U[u]['policies'][n]['cov_A'] for u in units], 2)} | "
                 f"{rng([U[u]['policies'][n]['cov_B'] for u in units], 2)} | {rng([U[u]['policies'][n]['fair_jain'] for u in units], 2)} |")
    L += ["", "RQ3: Pareto frontier of the 42 static configs on (G_safe, cov_A, cov_B), test means", "",
          "| family | frontier size | cov_A span | cov_B span | G_safe span | units with coverage trade-off (both spans ≥ 0.10) | units with G trade-off (span ≥ δ) |",
          "|---|---|---|---|---|---|---|"]
    for fa, us in fams.items():
        L.append(f"| {fa} | {rng([U[u]['pareto']['size'] for u in us], 0)} | {rng([U[u]['pareto']['cov_A'][1] - U[u]['pareto']['cov_A'][0] for u in us], 2)} | "
                 f"{rng([U[u]['pareto']['cov_B'][1] - U[u]['pareto']['cov_B'][0] for u in us], 2)} | {rng([U[u]['pareto']['G'][1] - U[u]['pareto']['G'][0] for u in us])} | "
                 f"{sum(U[u]['pareto']['coverage_tradeoff'] for u in us)}/{len(us)} | {sum(U[u]['pareto']['goodput_tradeoff'] for u in us)}/{len(us)} |")
    L += ["", "Concurrency sweep (opt static re-selected on val per C_g; test means, range over units)", "",
          "| C_g | S | G_safe | cov_A | cov_B | feasible configs (of 42) | guardrail util. | max executing | tracker S |", "|---|---|---|---|---|---|---|---|---|"]
    for cg in ("1", "2", "4", "8"):
        g = lambda m, d=3: rng([U[u]["cg"][cg][m] for u in units], d)  # noqa: E731
        L.append(f"| {cg} | {g('S')} | {g('G')} | {g('cov_A', 2)} | {g('cov_B', 2)} | {g('n_feasible_configs_test', 0)} | {g('util')} | {g('max_exec', 0)} | {g('tracker_S')} |")
    # Table 5
    L += ["", "## Table 5 — Static vs adaptive vs oracle (constrained score S, Δ vs opt static, test, mean [95 % CI])", "",
          "| family | unit | opt static S | best fixed ρ | Paper 10 | demand heur. | deadline-aware tracker | clairvoyant | oracle | oracle − hindsight static | "
          "phase tie ∩ | best deployable |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for u in units:
        R = U[u]
        v = R["vs_opt_static_S"]
        ph = R.get("phases")
        L.append(f"| {R['family']} | {u} | {f(R['policies']['opt_static']['S'])} | {ci(v['best_fixed_rho'])} | {ci(v['paper10_rho0.4'])} | "
                 f"{ci(v['demand_heuristic'])} | {ci(v['deadline_aware_tracker'])} | {ci(R['clairvoyant']['vs_opt_static']) if 'clairvoyant' in R else '—'} | "
                 f"{ci(R['oracle']['vs_opt_static'])} | {ci(R['oracle']['dynamic_hindsight'])} | "
                 f"{('{' + ', '.join(f'{x:.1f}' for x in ph['tie_intersection']) + '}') if ph else '—'} | {R['best_deployable']} |")
    # Table 6
    L += ["", "## Table 6 — Calibration sensitivity (per variant: range over units)", "",
          "| variant | opt static feasible (units) | best ρ at opt discipline | oracle schedule − opt static | best deployable − opt static | clairvoyant − opt static |",
          "|---|---|---|---|---|---|"]
    for vk in VARIANTS:
        rows = [U[u]["sensitivity"][vk] for u in units]
        L.append(f"| {vk} | {sum(r['opt_static_feasible'] for r in rows)}/{len(rows)} | {sorted({r['best_rho_at_opt_disc'] for r in rows})} | "
                 f"{rng([r['oracle_sched_vs_opt'] for r in rows], 3, True)} | {rng([r['best_dep_minus_opt'] for r in rows], 3, True)} | "
                 f"{rng([r.get('clairvoyant_vs_opt') for r in rows], 3, True)} |")
    # Table 7
    L += ["", "## Table 7 — PPO GO/NO-GO evidence (pre-registered criteria)", "",
          "| family | unit | C1 structural | C2 state-dependent | C3 beyond noise | C4 unmet after heuristics | C5 robust | C6 safe | meets |",
          "|---|---|---|---|---|---|---|---|---|"]
    for u in units:
        c = U[u]["criteria"]
        L.append(f"| {U[u]['family']} | {u} | {yn(c['C1'])} | {yn(c['C2'])} | {yn(c['C3'])} | {yn(c['C4'])} | {yn(c['C5'])} | {yn(c['C6'])} | {yn(c['meets'])} |")
    L += ["", f"Families with a unit meeting all criteria: {A['families_meeting'] or 'none'}. C7 (calibration): P1-G2 FAILED.", ""]
    # extras
    cat = A.get("categories", {})
    if cat:
        L += ["## Scenario categories (test phases of catalog units, from P1.5 manifests)", "",
              "| category | phases | units |", "|---|---|---|"]
        for k in ("A_dominant", "B_dominant", "contending", "single_tenant_active", "demand_below_budget", "demand_far_above_budget"):
            L.append(f"| {k} | {cat[k]} of {cat['phases']} | {', '.join(cat['units'].get(k, [])) or '—'} |")
        L.append("")
    L += ["## Phase landscape (constrained phase score by ρ at the unit's opt discipline)", ""]
    for u in units:
        ph = U[u].get("phases")
        if not ph:
            continue
        L.append(f"**{u}** ({U[u]['opt_static']}): tie ∩ = {{{', '.join(f'{x:.1f}' for x in ph['tie_intersection'])}}}"
                 f"{' → truly changes' if ph['truly_changes'] else ''}; " +
                 "; ".join(f"{n}: argmax {x['argmax']:.1f}, ties {{{', '.join(f'{y:.1f}' for y in x['tie_set'])}}}" for n, x in ph["phases"].items()))
        L.append("")
    L += ["## V1 objective diagnostic (J_v1 = G_safe + coverage_B under the decoupled model, FCFS-wc)", "",
          "| family | best ρ under J_v1 | cov_A at that ρ |", "|---|---|---|"]
    for fa, us in fams.items():
        L.append(f"| {fa} | {sorted({U[u]['v1_objective_diag']['best_rho_J_v1_decoupled'] for u in us})} | "
                 f"{rng([U[u]['v1_objective_diag']['cov_A_at_that_rho'] for u in us], 2)} |")
    L += ["", "## Supporting metrics per unit (opt static / tracker / oracle)", "",
          "| unit | UAR light / strong / bypass | switches/min tracker | ctrl µs tracker / demand | ρ mean tracker | imputed frac |", "|---|---|---|---|---|---|"]
    for u in units:
        p, t = U[u]["policies"]["opt_static"], U[u]["policies"]["deadline_aware_tracker"]
        L.append(f"| {u} | {f(p['uar_light'])} / {f(p['uar_strong'])} / {f(p['uar_bypass'])} | {f(t['switches_per_min'], 2)} | "
                 f"{f(t['overhead_ctrl_us'], 1)} / {f(U[u]['policies']['demand_heuristic']['overhead_ctrl_us'], 1)} | {f(t['rho_mean'], 2)} | {f(p['imputed_verdict_frac'], 2)} |")
    return "\n".join(L) + "\n"

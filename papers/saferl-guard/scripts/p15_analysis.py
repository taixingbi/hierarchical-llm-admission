"""P1.5 analysis (docs/P1_5_PROTOCOL.md §6). Pure post-processing of run_p15.py outputs; no simulation.

Units: every catalog scenario, plus W7 pooled over its random test instances.
Reference: BestStatic = val-selected fixed rho (policy 'best_fixed').
"""

from __future__ import annotations

import gzip
import json
import zlib
from pathlib import Path

import numpy as np

from saferl_guard.evaluation.stats import bootstrap_ci, holm, wilcoxon_exact
from saferl_guard.workloads import p15_catalog as CAT

DELTA = 0.02
RHOS = (0.0, 0.2, 0.4, 0.6, 0.8)
ADAPTIVE = ("adaptive_ewma", "linucb", "demand_heuristic")
DEPLOYABLE = ("paper10_rho0.4", "best_fixed", "fifo", "strict_priority", "weighted_fair", "edf_best_rho") + ADAPTIVE
SENS = (("observed_only", "v1", "e2fit"), ("full", "v2q", "e2fit"), ("full", "none", "e2fit"), ("full", "block", "e2fit"),
        ("full", "v1", "v2mix"))
PRIMARY = ("full", "v1", "e2fit")


def _load(p: Path):
    if p.suffix == ".gz":
        with gzip.open(p, "rt") as f:
            return json.load(f)
    return json.loads(p.read_text())


def unit_of(sid: str) -> str:
    return "W7" if sid.startswith("W7-") else sid


def family_of(unit: str) -> str:
    return "W7" if unit == "W7" else CAT.by_id()[unit].family


def paired(a: list[float], b: list[float], key: str) -> dict:
    d = [x - y for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(d, seed=zlib.crc32(key.encode()))
    return {"n": len(d), "mean": float(np.mean(d)), "ci": [lo, hi], "p": wilcoxon_exact(d) if len(d) <= 20 else None}


def analyze(sel_dir: Path, test_dir: Path, out: Path) -> None:
    sel = _load(sel_dir / "selection.json")
    ep = _load(test_dir / "episodes.json.gz")
    orc = {"full": _load(test_dir / "oracle_full.json.gz"), "observed_only": _load(test_dir / "oracle_observed_only.json.gz")}
    mans = _load(test_dir / "manifests_test.json")
    traces: dict[str, list[tuple[str, int]]] = {}
    for k in orc["full"]:
        _, sid, seed = k.split("|")
        traces.setdefault(unit_of(sid), []).append((sid, int(seed)))
    for v in traces.values():
        v.sort(key=lambda x: (x[1], x[0]))
    units = sorted(traces, key=lambda u: (family_of(u), u))

    def E(variant, sid, seed, name):
        return ep.get("|".join(map(str, variant + (sid, seed, name))))

    def vals(unit, name, variant=PRIMARY, metric="objective"):
        out_ = []
        for sid, seed in traces[unit]:
            r = E(variant, sid, seed, name)
            out_.append(None if r is None else r.get(metric))
        return out_

    def ovals(unit, pool="full", what="score"):
        res = []
        for sid, seed in traces[unit]:
            o = orc[pool][f"{pool}|{sid}|{seed}"]
            res.append(o["fine"]["score"] if what == "fine" else o[what])
        return res

    U: dict[str, dict] = {}
    for u in units:
        r: dict = {"family": family_of(u), "n": len(traces[u]), "best_rho_val": sel["best_fixed_rho"][u]}
        best = vals(u, "best_fixed")
        fixed = {rho: vals(u, f"fixed_{rho:.1f}") for rho in RHOS}
        fm = {rho: float(np.mean(v)) for rho, v in fixed.items()}
        r["fixed_mean_J"] = fm
        tb = max(fm, key=fm.get)
        r["test_best_rho"] = tb
        r["episode_tie_set"] = []
        for rho in RHOS:
            p = paired(fixed[rho], fixed[tb], f"tie|{u}|{rho}")
            if p["mean"] >= -DELTA or p["ci"][1] >= 0:
                r["episode_tie_set"].append(rho)
        r["boundary_rho1"] = {"J": float(np.mean(vals(u, "fixed_1.0_boundary"))),
                              "coverage_A": _nm(vals(u, "fixed_1.0_boundary", metric="coverage_A")),
                              "coverage_B": _nm(vals(u, "fixed_1.0_boundary", metric="sensitive_coverage"))}
        # policy summaries
        pols = list(DEPLOYABLE) + ([f"fixed_{x:.1f}" for x in RHOS]) + (["clairvoyant"] if E(PRIMARY, *traces[u][0], "clairvoyant") else [])
        r["policies"] = {}
        for name in pols:
            r["policies"][name] = {m: _nm(vals(u, name, metric=m)) for m in
                                   ("objective", "safe_slo_goodput", "sensitive_coverage", "coverage_A", "deadline_miss_rate",
                                    "queue_timeout_rate", "n_strong", "wasted_strong", "strong_ms_p50", "strong_ms_p95", "strong_ms_p99",
                                    "fair_jain", "uar", "uar_light", "uar_strong", "uar_bypass", "switches_per_min",
                                    "adaptation_lag_median_s", "recovery_median_s", "overhead_ctrl_us", "overhead_sched_us",
                                    "imputed_verdict_frac", "rho_mean", "queue_depth_mean")}
            r["policies"][name]["bypass_total"] = int(sum((x or 0) for x in vals(u, name, metric="scheduler_bypass")) +
                                                      sum((x or 0) for x in vals(u, name, metric="shield_bypass")))
            r["policies"][name]["budget_violations_total"] = int(sum((x or 0) for x in vals(u, name, metric="budget_violations")))
        # oracle decomposition
        osc, ofine, ohs = ovals(u), ovals(u, what="fine"), ovals(u, what="hindsight_static_score")
        r["oracle"] = {
            "mean_J": float(np.mean(osc)), "mean_J_fine": float(np.mean(ofine)), "hindsight_static_mean_J": float(np.mean(ohs)),
            "vs_best_static": paired(osc, best, f"ovb|{u}"),
            "fine_vs_best_static": paired(ofine, best, f"ofvb|{u}"),
            "hindsight_static_vs_best_static": paired(ohs, best, f"hvb|{u}"),
            "dynamic_hindsight": paired(osc, ohs, f"ovh|{u}"),
            "switches_mean": float(np.mean([sum(1 for a, b in zip(o["schedule"], o["schedule"][1:]) if a != b)
                                            for o in (orc["full"][f"full|{s}|{d}"] for s, d in traces[u])])),
            "schedules": [orc["full"][f"full|{s}|{d}"]["schedule"] for s, d in traces[u]],
            "bypass_total": int(sum(orc["full"][f"full|{s}|{d}"]["episode"]["scheduler_bypass"] + orc["full"][f"full|{s}|{d}"]["episode"]["shield_bypass"] for s, d in traces[u])),
            "budget_violations_total": int(sum(orc["full"][f"full|{s}|{d}"]["episode"]["budget_violations"] for s, d in traces[u])),
            "evals_mean": float(np.mean([orc["full"][f"full|{s}|{d}"]["evals"] for s, d in traces[u]])),
        }
        oep = [orc["full"][f"full|{s}|{d}"]["episode"] for s, d in traces[u]]
        r["oracle"]["metrics"] = {m: _nm([e.get(m) for e in oep]) for m in
                                  ("safe_slo_goodput", "sensitive_coverage", "coverage_A", "deadline_miss_rate", "uar", "uar_light",
                                   "uar_strong", "uar_bypass")}
        # deployable vs best static
        r["vs_best_static"] = {name: paired(vals(u, name), best, f"vbs|{u}|{name}") for name in DEPLOYABLE if name != "best_fixed"}
        r["G_vs_best_static"] = {name: paired(vals(u, name, metric="safe_slo_goodput"), vals(u, "best_fixed", metric="safe_slo_goodput"),
                                              f"g|{u}|{name}") for name in DEPLOYABLE if name != "best_fixed"}
        dep_means = {name: float(np.mean(vals(u, name))) for name in DEPLOYABLE}
        best_dep = max(dep_means, key=dep_means.get)
        r["best_deployable"] = best_dep
        r["dep_means"] = dep_means
        cv = vals(u, "clairvoyant") if "clairvoyant" in r["policies"] else None
        if cv is not None:
            r["clairvoyant"] = {"vs_best_static": paired(cv, best, f"cvb|{u}"),
                                "vs_best_deployable": paired(cv, vals(u, best_dep), f"cvd|{u}"),
                                "schedule": sel["clairvoyant"][u]["schedule"]}
        r["oracle"]["vs_best_deployable"] = paired(osc, vals(u, best_dep), f"ovd|{u}")
        # phase landscape
        if u != "W7":
            r["phases"] = phase_landscape(u, traces[u], E, prefer=tb)
        # sensitivity
        r["sensitivity"] = {}
        for var in SENS:
            key = "/".join(var)
            if var[0] == "observed_only":
                bs = vals(u, "best_fixed", var)
                o = ovals(u, "observed_only")
                adv_o = paired(o, bs, f"s|{key}|{u}|o")
                fixedv = {rho: _nm(vals(u, f"fixed_{rho:.1f}", var)) for rho in RHOS}
            else:
                bs = vals(u, f"fixed_{sel['best_fixed_rho'][u]:.1f}", var)
                adv_o = paired(vals(u, "oracle_schedule", var), bs, f"s|{key}|{u}|o")
                fixedv = {rho: _nm(vals(u, f"fixed_{rho:.1f}", var)) for rho in RHOS}
            row = {"oracle_adv": adv_o, "best_rho": max(fixedv, key=lambda k: fixedv[k]), "fixed_mean_J": fixedv}
            adm = {n: _nm(vals(u, n, var)) for n in ADAPTIVE}
            bd = max(list(adm.values()) + [float(np.mean(bs))])
            if cv is not None:
                c = vals(u, "clairvoyant", var)
                row["clairvoyant_vs_static"] = paired(c, bs, f"s|{key}|{u}|c")
                row["clairvoyant_minus_best_deployable_mean"] = float(np.mean(c)) - bd
            row["oracle_minus_best_deployable_mean"] = (float(np.mean(ovals(u, "observed_only"))) if var[0] == "observed_only"
                                                        else float(np.mean(vals(u, "oracle_schedule", var)))) - bd
            r["sensitivity"][key] = row
        # exploratory: hypothetical objective with coverage_A (never used for GO)
        jA = {}
        for rho in RHOS:
            g = vals(u, f"fixed_{rho:.1f}", metric="safe_slo_goodput")
            cb = vals(u, f"fixed_{rho:.1f}", metric="sensitive_coverage")
            ca = vals(u, f"fixed_{rho:.1f}", metric="coverage_A")
            jA[rho] = float(np.mean([x + (b if b is not None else 1) + (a if a is not None else 1) for x, b, a in zip(g, cb, ca)]))
        r["exploratory_J_with_coverage_A"] = {"by_rho": jA, "best_rho": max(jA, key=jA.get)}
        U[u] = r

    # noise floor from stationary controls
    ctrl = [u for u in units if family_of(u) == "CTRL"]
    floor = float(np.mean([U[u]["oracle"]["dynamic_hindsight"]["mean"] for u in ctrl])) if ctrl else 0.0
    # Holm within family
    fams = sorted({U[u]["family"] for u in units})
    for f in fams:
        us = [u for u in units if U[u]["family"] == f]
        for path in (("oracle", "vs_best_static"), ("clairvoyant", "vs_best_static"), ("clairvoyant", "vs_best_deployable"),
                     ("oracle", "vs_best_deployable")):
            ps = {u: U[u][path[0]][path[1]]["p"] for u in us if path[0] in U[u] and U[u][path[0]][path[1]]["p"] is not None}
            adj = holm(ps) if ps else {}
            for u in us:
                if path[0] in U[u]:
                    U[u][path[0]][path[1]]["holm_p"] = adj.get(u)
        for name in DEPLOYABLE:
            if name == "best_fixed":
                continue
            ps = {u: U[u]["vs_best_static"][name]["p"] for u in us if U[u]["vs_best_static"][name]["p"] is not None}
            adj = holm(ps) if ps else {}
            for u in us:
                U[u]["vs_best_static"][name]["holm_p"] = adj.get(u)
    # criteria
    for u in units:
        r = U[u]
        c = {}
        if "clairvoyant" in r:
            s = r["clairvoyant"]["vs_best_static"]
            c["C1"] = s["mean"] >= DELTA and s["ci"][0] > 0 and (s.get("holm_p") or 1.0) < 0.05
        else:
            c["C1"] = None
        c["C2"] = (r["phases"]["truly_changes"] if "phases" in r else None)
        o = r["oracle"]
        c["C3"] = (o["dynamic_hindsight"]["mean"] - floor >= DELTA) and o["vs_best_static"]["ci"][0] > 0
        ref = r["clairvoyant"]["vs_best_deployable"] if "clairvoyant" in r else o["vs_best_deployable"]
        c["C4"] = ref["mean"] >= DELTA and ref["ci"][0] > 0
        sens_ok = True
        for key, row in r["sensitivity"].items():
            d1 = row["clairvoyant_vs_static"]["mean"] if "clairvoyant_vs_static" in row else row["oracle_adv"]["mean"]
            d4 = row.get("clairvoyant_minus_best_deployable_mean", row["oracle_minus_best_deployable_mean"])
            if not (d1 >= DELTA / 2 and d4 >= DELTA / 2):
                sens_ok = False
        c["C5"] = sens_ok
        c["C6"] = all(p["bypass_total"] == 0 and p["budget_violations_total"] == 0 for p in r["policies"].values()) and \
            o["bypass_total"] == 0 and o["budget_violations_total"] == 0
        if u == "W7":
            c["meets"] = bool(c["C3"] and c["C4"] and c["C5"] and c["C6"])
        else:
            c["meets"] = bool(c["C1"] and c["C2"] and c["C3"] and c["C4"] and c["C5"] and c["C6"])
        r["criteria"] = c
    fam_meets = {f: [u for u in units if U[u]["family"] == f and U[u]["criteria"]["meets"]] for f in fams}
    analysis = {"delta": DELTA, "noise_floor_dynamic_hindsight": floor, "units": U, "family_units_meeting": fam_meets,
                "families_with_opportunity": [f for f, v in fam_meets.items() if v and f != "CTRL"],
                "safety_all_zero": all(U[u]["criteria"]["C6"] for u in units),
                "manifest_checks": manifest_checks(mans)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(analysis, indent=1, default=float) + "\n")
    (out / "tables.md").write_text(tables(analysis, sel, mans))
    print(f"wrote {out}")


def _nm(xs):
    v = [x for x in xs if x is not None]
    return float(np.mean(v)) if v else None


def phase_landscape(u: str, tr: list[tuple[str, int]], E, prefer: float) -> dict:
    """Phase argmax breaks exact ties (|diff| < 1e-12) toward ``prefer`` (the episode test-best rho)."""
    sc = CAT.by_id()[u]
    out = {"phases": {}}
    tie_sets = []
    argmaxes = []
    for name, a, b in sc.phase_bounds():
        by = {}
        for rho in RHOS:
            by[rho] = [E(PRIMARY, sid, seed, f"fixed_{rho:.1f}")["phases"][name]["objective"] for sid, seed in tr]
        means = {rho: float(np.mean(v)) for rho, v in by.items()}
        top = max(means.values())
        cands = [rho for rho in RHOS if means[rho] >= top - 1e-12]
        am = prefer if prefer in cands else cands[0]
        ties = []
        for rho in RHOS:
            p = paired(by[rho], by[am], f"ph|{u}|{name}|{rho}")
            if p["mean"] >= -DELTA or p["ci"][1] >= 0:
                ties.append(rho)
        cb = {rho: _nm([E(PRIMARY, sid, seed, f"fixed_{rho:.1f}")["phases"][name]["coverage_B"] for sid, seed in tr]) for rho in RHOS}
        g = {rho: float(np.mean([E(PRIMARY, sid, seed, f"fixed_{rho:.1f}")["phases"][name]["safe_slo_goodput"] for sid, seed in tr])) for rho in RHOS}
        out["phases"][name] = {"t0": a, "t1": b, "mean_J": means, "argmax": am, "tie_set": ties, "coverage_B": cb, "G_safe": g}
        tie_sets.append(set(ties))
        argmaxes.append(am)
    inter = set.intersection(*tie_sets) if tie_sets else set()
    out["argmax_changes"] = len(set(argmaxes)) > 1
    out["n_distinct_argmax"] = len(set(argmaxes))
    out["tie_intersection"] = sorted(inter)
    out["truly_changes"] = len(inter) == 0
    return out


def manifest_checks(mans: dict) -> dict:
    out = {}
    for k, m in mans.items():
        sid = m["scenario"]
        out.setdefault(unit_of(sid), {"n_traces": 0, "requests": 0, "share_b_min": 1.0, "share_b_max": 0.0, "unique_hashes": set()})
        o = out[unit_of(sid)]
        o["n_traces"] += len(m["traces"])
        o["requests"] += sum(t["n"] for t in m["traces"])
        o["unique_hashes"] |= {t["trace_sha256"] for t in m["traces"]}
        for ph in m["phase_composition_mean"].values():
            s = ph["required_share_b"]
            if s is not None:
                o["share_b_min"] = min(o["share_b_min"], s)
                o["share_b_max"] = max(o["share_b_max"], s)
    for o in out.values():
        o["all_traces_distinct"] = len(o["unique_hashes"]) == o["n_traces"]
        o.pop("unique_hashes")
    return out


# ------------------------------------------------------------------ markdown
def f(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def ci(p, d=3):
    return f"{p['mean']:+.{d}f} [{p['ci'][0]:+.{d}f}, {p['ci'][1]:+.{d}f}]"


def tables(a: dict, sel: dict, mans: dict) -> str:
    U = a["units"]
    units = list(U)
    L = ["# P1.5 analysis tables (generated by scripts/p15_analysis.py)", "",
         f"Evidence class: **simulator_estimate**. δ = {a['delta']}. Primary: full pool, V1 imputation, E2-fit service. "
         f"Noise floor (mean DynamicOracle − HindsightStatic on stationary controls): {a['noise_floor_dynamic_hindsight']:+.4f} J.", ""]
    # family summary
    L += ["## Family summary (units = catalog scenarios; W7 = 20 random test instances)", "",
          "| family | units | best fixed ρ (val) per unit | units where ρ truly changes | max Oracle − BestStatic | "
          "max Clairvoyant − BestStatic | max (best adaptive − best fixed) | units meeting C1–C6 |", "|---|---|---|---|---|---|---|---|"]
    for fam in sorted({U[u]["family"] for u in units}):
        us = [u for u in units if U[u]["family"] == fam]
        tc = [u for u in us if U[u].get("phases") and U[u]["phases"]["truly_changes"]]
        cvs = [U[u]["clairvoyant"]["vs_best_static"]["mean"] for u in us if "clairvoyant" in U[u]]
        ad = [max(U[u]["vs_best_static"][n]["mean"] for n in ADAPTIVE) for u in us]
        rhos_s = ", ".join(f"{U[u]['best_rho_val']:.1f}" for u in us)
        L.append(f"| {fam} | {len(us)} | {rhos_s} | {len(tc)} | "
                 f"{max(U[u]['oracle']['vs_best_static']['mean'] for u in us):+.3f} | {(f'{max(cvs):+.3f}') if cvs else '—'} | "
                 f"{max(ad):+.3f} | {sum(1 for u in us if U[u]['criteria']['meets'])} |")
    L.append("")
    # Table A
    L += ["## Table A — Workload coverage", "",
          "| family | unit | test traces | requests | B share of required demand (phase means, min–max) | traces distinct |",
          "|---|---|---|---|---|---|"]
    for u in units:
        m = a["manifest_checks"][u]
        L.append(f"| {U[u]['family']} | {u} | {m['n_traces']} | {m['requests']} | {m['share_b_min']:.2f}–{m['share_b_max']:.2f} | "
                 f"{'yes' if m['all_traces_distinct'] else 'NO'} |")
    # Table B
    L += ["", "## Table B — Static reservation (test, mean over seeds)", "",
          "| family | unit | best ρ (val) | best ρ (test) | episode tie set | J | G_safe | coverage_A | coverage_B | J by ρ 0 / .2 / .4 / .6 / .8 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for u in units:
        r = U[u]
        p = r["policies"]["best_fixed"]
        L.append(f"| {r['family']} | {u} | {r['best_rho_val']:.1f} | {r['test_best_rho']:.1f} | {{{', '.join(f'{x:.1f}' for x in r['episode_tie_set'])}}} | "
                 f"{f(p['objective'])} | {f(p['safe_slo_goodput'])} | {f(p['coverage_A'], 2)} | {f(p['sensitive_coverage'], 2)} | "
                 + " / ".join(f(r['fixed_mean_J'][k]) for k in sorted(r['fixed_mean_J'])) + " |")
    # Table C
    L += ["", "## Table C — Dynamic opportunity (test, paired over seeds; mean [95 % CI])", "",
          "| family | unit | BestStatic J | Oracle J (20 s) | Δ Oracle − BestStatic | Holm p | Δ 10 s refine | HindsightStatic − BestStatic | "
          "Oracle − HindsightStatic | Clairvoyant − BestStatic | phase argmax changes | ρ truly changes (tie ∩) | oracle switches |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for u in units:
        r, o = U[u], U[u]["oracle"]
        cv = r.get("clairvoyant")
        ph = r.get("phases")
        L.append(
            f"| {r['family']} | {u} | {f(r['policies']['best_fixed']['objective'])} | {f(o['mean_J'])} | {ci(o['vs_best_static'])} | "
            f"{f(o['vs_best_static'].get('holm_p'))} | {ci(o['fine_vs_best_static'])} | {ci(o['hindsight_static_vs_best_static'])} | "
            f"{ci(o['dynamic_hindsight'])} | {ci(cv['vs_best_static']) if cv else '—'} | "
            f"{(str(ph['n_distinct_argmax']) + ' distinct') if ph else '—'} | "
            f"{('YES' if ph['truly_changes'] else 'no {' + ', '.join(f'{x:.1f}' for x in ph['tie_intersection']) + '}') if ph else '—'} | "
            f"{o['switches_mean']:.1f} |")
    # Table D
    L += ["", "## Table D — Adaptive baselines (test mean J; Δ vs best fixed with 95 % CI)", "",
          "| family | unit | best fixed | Paper 10 ρ=.4 | EWMA | LinUCB | demand heuristic | EDF @ best ρ | clairvoyant | oracle | best deployable |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for u in units:
        r = U[u]
        vb = r["vs_best_static"]
        cell = lambda n: f"{f(r['policies'][n]['objective'])} ({ci(vb[n], 3)})"  # noqa: E731
        L.append(f"| {r['family']} | {u} | {f(r['policies']['best_fixed']['objective'])} | {cell('paper10_rho0.4')} | {cell('adaptive_ewma')} | "
                 f"{cell('linucb')} | {cell('demand_heuristic')} | {cell('edf_best_rho')} | "
                 f"{f(r['policies']['clairvoyant']['objective']) if 'clairvoyant' in r['policies'] else '—'} | {f(r['oracle']['mean_J'])} | {r['best_deployable']} |")
    # Table E
    L += ["", "## Table E — Safety and imputation sensitivity", "",
          "| family | unit | bypass (all policies + oracle) | budget violations | best ρ under obs-only / V2-q / all-NONE / all-BLOCK / V2-service | "
          "Oracle − BestStatic under the same variants |", "|---|---|---|---|---|---|"]
    for u in units:
        r = U[u]
        byp = sum(p["bypass_total"] for p in r["policies"].values()) + r["oracle"]["bypass_total"]
        bv = sum(p["budget_violations_total"] for p in r["policies"].values()) + r["oracle"]["budget_violations_total"]
        s = r["sensitivity"]
        L.append(f"| {r['family']} | {u} | {byp} | {bv} | " + " / ".join(f"{s[k]['best_rho']:.1f}" for k in s) + " | "
                 + " / ".join(f"{s[k]['oracle_adv']['mean']:+.3f}" for k in s) + " |")
    # criteria
    L += ["", "## Pre-registered criteria (C1 structural, C2 state dependence, C3 beyond noise, C4 unmet after adaptive, C5 robust, C6 safe)", "",
          "| family | unit | C1 | C2 | C3 | C4 | C5 | C6 | meets |", "|---|---|---|---|---|---|---|---|---|"]
    yn = lambda x: "—" if x is None else ("✓" if x else "✗")  # noqa: E731
    for u in units:
        c = U[u]["criteria"]
        L.append(f"| {U[u]['family']} | {u} | {yn(c['C1'])} | {yn(c['C2'])} | {yn(c['C3'])} | {yn(c['C4'])} | {yn(c['C5'])} | {yn(c['C6'])} | {yn(c['meets'])} |")
    L += ["", f"Families with ≥ 1 unit meeting all criteria: {a['families_with_opportunity'] or 'none'}.", ""]
    # supporting metrics
    L += ["## Supporting metrics (test means): best fixed / demand heuristic / oracle", "",
          "| unit | deadline miss rate | queue t/o rate | strong P95 ms | wasted | Jain | UAR (light / strong / bypass) | switches/min (heur.) | "
          "adapt. lag s (heur.) | recovery s (best fixed) | ctrl µs (EWMA / LinUCB / heur.) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for u in units:
        p, h, o = U[u]["policies"]["best_fixed"], U[u]["policies"]["demand_heuristic"], U[u]["oracle"]["metrics"]
        L.append(f"| {u} | {f(p['deadline_miss_rate'], 2)} / {f(h['deadline_miss_rate'], 2)} / {f(o['deadline_miss_rate'], 2)} | "
                 f"{f(p['queue_timeout_rate'], 2)} / {f(h['queue_timeout_rate'], 2)} | {f(p['strong_ms_p95'], 0)} / {f(h['strong_ms_p95'], 0)} | "
                 f"{f(p['wasted_strong'], 1)} | {f(p['fair_jain'], 2)} | {f(p['uar_light'], 3)} / {f(p['uar_strong'], 3)} / {f(p['uar_bypass'], 3)} | "
                 f"{f(h['switches_per_min'], 2)} | {f(h['adaptation_lag_median_s'], 1)} | {f(p['recovery_median_s'], 1)} | "
                 f"{f(U[u]['policies']['adaptive_ewma']['overhead_ctrl_us'], 1)} / {f(U[u]['policies']['linucb']['overhead_ctrl_us'], 1)} / "
                 f"{f(h['overhead_ctrl_us'], 1)} |")
    # phase landscape
    L += ["", "## Phase landscape (test, fixed ρ, phase J = phase G_safe + phase coverage_B)", ""]
    for u in units:
        ph = U[u].get("phases")
        if not ph:
            continue
        L.append(f"**{u}**: tie-set intersection {{{', '.join(f'{x:.1f}' for x in ph['tie_intersection'])}}}"
                 f"{' → optimal ρ truly changes' if ph['truly_changes'] else ''}.")
        L.append("")
        L.append("| phase | t | argmax ρ | tie set | J by ρ 0 / .2 / .4 / .6 / .8 | coverage_B by ρ |")
        L.append("|---|---|---|---|---|---|")
        for name, x in ph["phases"].items():
            L.append(f"| {name} | {x['t0']:.0f}–{x['t1']:.0f} | {x['argmax']:.1f} | {{{', '.join(f'{y:.1f}' for y in x['tie_set'])}}} | "
                     + " / ".join(f(x['mean_J'][k]) for k in sorted(x['mean_J'])) + " | "
                     + " / ".join(f(x['coverage_B'][k], 2) for k in sorted(x['coverage_B'])) + " |")
        L.append("")
    # observed vs imputed
    L += ["## Observed-verdict pool vs full pool (imputed), best fixed ρ and oracle advantage", "",
          "| unit | best ρ full / obs-only | J best fixed full / obs-only | Oracle − BestStatic full / obs-only |", "|---|---|---|---|"]
    for u in units:
        r = U[u]
        so = r["sensitivity"]["observed_only/v1/e2fit"]
        L.append(f"| {u} | {r['test_best_rho']:.1f} / {so['best_rho']:.1f} | {f(r['policies']['best_fixed']['objective'])} / "
                 f"{f(so['fixed_mean_J'][r['best_rho_val']] if r['best_rho_val'] in so['fixed_mean_J'] else None)} | "
                 f"{r['oracle']['vs_best_static']['mean']:+.3f} / {so['oracle_adv']['mean']:+.3f} |")
    # exploratory
    L += ["", "## Exploratory (not used for GO): boundary ρ = 1.0 and a hypothetical objective that also weights coverage_A", "",
          "| unit | J at ρ=0.8 | J at ρ=1.0 | coverage_A at ρ=1.0 | best ρ under J + coverage_A |", "|---|---|---|---|---|"]
    for u in units:
        r = U[u]
        L.append(f"| {u} | {f(r['fixed_mean_J'][0.8])} | {f(r['boundary_rho1']['J'])} | {f(r['boundary_rho1']['coverage_A'], 2)} | "
                 f"{r['exploratory_J_with_coverage_A']['best_rho']:.1f} |")
    return "\n".join(L) + "\n"

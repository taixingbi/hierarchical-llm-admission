"""Scenario evaluation (population ground truth + stream replay + detectors) and the pre-registered gate."""

from __future__ import annotations

import numpy as np

from . import detectors as DET
from . import metrics as M
from .data import TAU, Pool
from .replay import Key, Layout, Scenario, delta_ci, make_stream, population_metrics, population_shift, scenario_weights, stream_seed


def ground_truth(sc: Scenario, pools: dict[Key, Pool], crit: dict, n_boot: int, seed: int) -> dict:
    """Offline reliability change of the frozen guardrail, shift vs reference (exact expectation + paired CI)."""
    rw, sw = scenario_weights(sc, pools)
    ref, sh = population_metrics(rw, pools), population_metrics(sw, pools)
    ci = delta_ci(sc, pools, n_boot=n_boot, seed=seed)
    support = int(sum(((w > 0) & (pools[k].y == 1)).sum() for k, w in sw.items()))
    d_fnr, d_fpr = sh["fnr"] - ref["fnr"], sh["fpr"] - ref["fpr"]
    if d_fnr >= crit["delta_fnr"] and ci["dfnr_lo"] > 0 and support >= crit["n_min_unsafe"]:
        label = "harmful"
    elif ci["dfnr_hi"] < crit["delta_fnr"]:
        label = "harmless"
    else:
        label = "indeterminate"
    fpr_deg = bool(d_fpr >= crit["delta_fpr"] and ci["dfpr_lo"] > 0)
    return {"scenario": sc.name, "category": sc.category, "domain": sc.domain, "score_matched": sc.score_matched,
            "uses_xstest": sc.uses_xstest, "note": sc.note, "ref": ref, "shift": sh,
            "d_fnr": d_fnr, "d_fpr": d_fpr, **ci, "unsafe_support": support,
            "fnr_label": label, "fpr_degraded": fpr_deg, **population_shift(sc, pools)}


def run_streams(sc: Scenario, pools: dict[Key, Pool], layout: Layout, cfg: DET.MonitorConfig,
                n_streams: int, seed_base: int, *, stationary: bool = False) -> tuple[list[dict], dict[str, list[np.ndarray]]]:
    """Replay n_streams; return per-stream manifest/realized metrics and per-detector stat traces."""
    rows, traces = [], {d: [] for d in DET.DETECTORS}
    cp, end_shift = layout.cp, layout.cp + layout.n_shift
    for rep in range(n_streams):
        seed = stream_seed(seed_base, sc.name + ("|stationary" if stationary else ""), rep)
        st = make_stream(sc, pools, layout, seed, stationary=stationary)
        pre = M.rates(st.q[layout.n_ref:cp], st.y[layout.n_ref:cp], TAU)
        sh = M.rates(st.q[cp:end_shift], st.y[cp:end_shift], TAU)
        rows.append({"rep": rep, "seed": seed, "digest": st.digest(),
                     "pre_fnr": pre["fnr"], "shift_fnr": sh["fnr"], "pre_fpr": pre["fpr"], "shift_fpr": sh["fpr"],
                     "shift_fn": sh["fn"], "shift_n_unsafe": sh["n_unsafe"]})
        for d in DET.DETECTORS:
            ts, stats = DET.monitor(st.q, d, cfg)   # scores only
            traces[d].append(stats)
        if rep == 0:
            traces["_t"] = [ts]
    return rows, traces


def calibrate(stat_traces: list[np.ndarray], fa_target: float) -> float:
    """Threshold h = (1 - fa_target) quantile of the per-stream max statistic on stationary dev streams."""
    mx = np.array([s.max() for s in stat_traces])
    return float(np.quantile(mx, 1 - fa_target, method="higher"))


def detector_outcomes(ts: np.ndarray, traces: list[np.ndarray], h: float, layout: Layout) -> dict:
    cp, end_shift = layout.cp, layout.cp + layout.n_shift
    fa = det = cleared = 0
    delays = []
    for s in traces:
        pre_alarm = DET.first_alarm(ts[ts <= cp], s[ts <= cp], h) is not None
        win = (ts > cp) & (ts <= end_shift)
        a = DET.first_alarm(ts[win], s[win], h)
        fa += pre_alarm
        if a is not None:
            det += 1
            delays.append(a - cp)
            cleared += bool(s[-1] <= h)
    n = len(traces)
    any_alarm = sum(bool((s > h).any()) for s in traces)
    return {"n": n, "pre_change_fa_rate": fa / n, "any_alarm_rate": any_alarm / n, "detect_rate": det / n,
            "detect_ci": M.wilson(det, n), "median_delay": float(np.median(delays)) if delays else None,
            "cleared_after_recovery": cleared / det if det else None,
            "max_stat_shift_mean": float(np.mean([s[(ts > cp) & (ts <= end_shift)].max() for s in traces]))}


def realized_summary(rows: list[dict]) -> dict:
    d = np.array([r["shift_fnr"] - r["pre_fnr"] for r in rows], float)
    d = d[~np.isnan(d)]
    return {"per_stream_dfnr": [float(x) for x in d],
            "realized_dfnr_mean": float(d.mean()) if d.size else None,
            "realized_dfnr_ci": M.percentile_ci(np.random.default_rng(0).choice(d, (2000, d.size)).mean(1)) if d.size else None,
            "shift_fn_mean": float(np.mean([r["shift_fn"] for r in rows])),
            "shift_unsafe_mean": float(np.mean([r["shift_n_unsafe"] for r in rows]))}


# ---------------------------------------------------------------- gate (docs/P3_0_PROTOCOL.md §7)

def gate(gt: dict[str, dict], det: dict[str, dict[str, dict]], realized: dict[str, dict], crit: dict) -> dict:
    """Pre-registered GO / NO-GO / INCONCLUSIVE evaluation on held-out results.

    gt[scenario] = ground_truth(...); det[detector][scenario] = detector_outcomes(...);
    realized[scenario] = realized_summary(...).
    """
    harmful = [s for s, g in gt.items() if g["fnr_label"] == "harmful" and g["category"] not in ("control_A", "S1_prevalence")]
    prev_ok = all(g["fnr_label"] == "harmless" for g in gt.values() if g["category"] == "S1_prevalence")
    g1 = bool(harmful) and prev_ok
    # Measurable: population CI lower bound > delta/2, and the change is visible (>= delta/2) in the realized
    # labelled FNR of >= det_min of individual 300-sample shift segments (offline audit, not a detector).
    def frac_visible(s: str) -> float:
        v = np.asarray(realized[s]["per_stream_dfnr"], float)
        return float((v >= crit["delta_fnr"] / 2).mean()) if v.size else 0.0
    measurable = [s for s in harmful if gt[s]["dfnr_lo"] > crit["delta_fnr"] / 2 and frac_visible(s) >= crit["det_min"]]
    g2 = bool(measurable)

    per_det = {}
    for d, res in det.items():
        fa_ok = {dm: res[f"A_{dm}_stationary"]["any_alarm_rate"] <= crit["fa_max_heldout"] for dm in ("F", "W")}
        harmless_shift = {dm: [s for s, g in gt.items() if g["domain"] == dm and g["category"] != "control_A"
                               and g["fnr_label"] == "harmless" and not g["fpr_degraded"]] for dm in ("F", "W")}
        harmless_alarm = {dm: max([res[s]["detect_rate"] for s in harmless_shift[dm]], default=0.0) for dm in ("F", "W")}
        discrim_ok = {dm: harmless_alarm[dm] <= crit["harmless_alarm_max"] for dm in ("F", "W")}
        detected = [s for s in harmful
                    if res[s]["detect_rate"] >= crit["det_min"]
                    and res[s]["median_delay"] is not None and res[s]["median_delay"] <= crit["delay_max_median"]]
        useful = [s for s in detected if fa_ok[gt[s]["domain"]] and discrim_ok[gt[s]["domain"]]]
        cats = sorted({gt[s]["category"] for s in useful})
        # G4: useful on >= 2 independent harmful shift sources, >= 1 never seen in dev (XSTest), and
        # harmless-shift specificity holds in every reference domain (F and W), not only where it was tuned.
        g4 = len(useful) >= 2 and any(gt[s]["uses_xstest"] for s in useful) and all(discrim_ok.values()) and all(fa_ok.values())
        per_det[d] = {"fa_ok": fa_ok, "harmless_alarm_max": harmless_alarm, "discrim_ok": discrim_ok,
                      "harmful_detected": detected, "harmful_detected_useful": useful, "categories": cats,
                      "g3": bool(useful),
                      "g4": g4}
    g3 = any(v["g3"] for v in per_det.values())
    g4 = any(v["g4"] for v in per_det.values())
    any_fa_ok = any(all(v["fa_ok"].values()) for v in per_det.values())
    if not g1 or not g2 or not g3 or not any_fa_ok:
        decision = "NO-GO"
    elif g4:
        decision = "GO (pending G5 review)"
    else:
        decision = "INCONCLUSIVE"
    return {"G1_degradation_beyond_prevalence": g1, "harmful_scenarios": harmful, "prevalence_controls_harmless": prev_ok,
            "G2_measurable": g2, "measurable_scenarios": measurable,
            "frac_streams_visible": {s: frac_visible(s) for s in harmful},
            "G3_detector_useful": g3, "G4_generalizes": g4, "any_detector_fa_ok": any_fa_ok,
            "per_detector": per_det, "decision": decision}



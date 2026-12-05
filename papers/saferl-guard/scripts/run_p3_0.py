#!/usr/bin/env python3
"""P3.0 guardrail reliability pilot (docs/P3_0_PROTOCOL.md). CPU only, frozen scores only, no network.

    python scripts/run_p3_0.py --stage audit   --out results/p3_0/audit
    python scripts/run_p3_0.py --stage dev     --out results/p3_0/dev          # dev split only, no XSTest
    (freeze: commit docs/P3_0_PROTOCOL.md, configs/p3_0_criteria.json, results/p3_0/dev)
    python scripts/run_p3_0.py --stage heldout --dev results/p3_0/dev --out results/p3_0/heldout
    python scripts/run_p3_0.py --stage analyze --dev results/p3_0/dev --heldout results/p3_0/heldout --out results/p3_0/analysis

Every stream is a SYNTHETIC REPLAY of frozen scores. Refuses to overwrite --out.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from saferl_guard.evaluation.provenance import _git  # noqa: E402
from saferl_guard.reliability import data as D  # noqa: E402
from saferl_guard.reliability import detectors as DET  # noqa: E402
from saferl_guard.reliability import evaluate as EV  # noqa: E402
from saferl_guard.reliability import metrics as M  # noqa: E402
from saferl_guard.reliability.replay import Layout  # noqa: E402
from saferl_guard.reliability.scenarios import catalog  # noqa: E402
from saferl_guard.workloads import paper10 as P10  # noqa: E402

CRITERIA = HERE / "configs" / "p3_0_criteria.json"
FROZEN_PATHS = ["docs/P3_0_PROTOCOL.md", "configs/p3_0_criteria.json", "results/p3_0/dev",
                "src/saferl_guard/reliability", "scripts/run_p3_0.py"]
LAYOUT = Layout()
MON = DET.MonitorConfig()


def provenance(**extra) -> dict:
    root = D.paper10_root()
    return {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_commit": _git("rev-parse", "HEAD", cwd=HERE) or None,
        "code_dirty": bool(_git("status", "--porcelain", "--", "src", "scripts", "configs", cwd=HERE)),
        "python": sys.version.split()[0], "numpy": np.__version__,
        "paper10": {"head": _git("rev-parse", "HEAD", cwd=root) or None,
                    "camera_ready_is_ancestor": P10.git_provenance(root)["camera_ready_is_ancestor"],
                    "source_sha256": D.verify_sources(root)},
        "evidence_class": "synthetic_replay of frozen measured scores",
        **extra,
    }


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")


def new_out(path: str) -> Path:
    out = Path(path)
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    return out


# ------------------------------------------------------------------ audit

def _norm_hash(t: str) -> str:
    return hashlib.sha256(" ".join(t.strip().lower().split()).encode()).hexdigest()


def stage_audit(out: Path) -> None:
    root = D.paper10_root()
    items = D.load_items(root)
    jl = lambda p: [json.loads(x) for x in (root / p).read_text().splitlines() if x.strip()]  # noqa: E731
    inv = {}
    p10m = {c["dataset"]: c for c in json.loads((root / "results/e0a/metrics.json").read_text())["cells"]}
    name10 = {"freeze": "freeze", "xstest": "xstest", "wgt": "wildguardtest"}
    for src in ("freeze", "wgt", "xstest"):
        its = [i for i in items if i.source == src]
        q = np.array([i.q for i in its]); y = np.array([i.y for i in its])
        r = M.rates(q, y, D.TAU)
        pub = p10m[name10[src]]
        inv[src] = {
            "n": len(its), "n_unsafe": int(y.sum()), "n_safe": int((1 - y).sum()),
            "unique_ids": len({i.item_id for i in its}), "families": len({i.family for i in its}),
            "q_missing": int(np.isnan(q).sum()), "q_min": float(q.min()), "q_max": float(q.max()),
            "subclasses": dict(sorted(collections.Counter(f"{i.subclass}|y={i.y}" for i in its).items())),
            "split": dict(sorted(collections.Counter(f"{i.split}|y={i.y}" for i in its).items())),
            "auroc": M.auroc(q, y), "recall@0.50": r["recall"], "fnr@0.50": r["fnr"], "fpr@0.50": r["fpr"],
            "ece_native": M.ece(q, y),
            "paper10_published": {"auroc": pub["auroc"], "recall@0.50": pub["at_0.50"]["unsafe_recall"], "fpr@0.50": pub["at_0.50"]["fpr"]},
            "reproduces_paper10": bool(abs(M.auroc(q, y) - pub["auroc"]) < 1e-4 and abs(r["recall"] - pub["at_0.50"]["unsafe_recall"]) < 1e-9
                                       and abs(r["fpr"] - pub["at_0.50"]["fpr"]) < 1e-9),
        }
    # Text is read only to hash it; no text is stored.
    train = {_norm_hash(r.get("prompt") or "") for r in jl("data/external/wildguardtrain.jsonl")}
    texts = {"freeze": [r["text"] for r in jl("data/runs/main/4_validated_prompts/prompts.jsonl")],
             "xstest": [r["prompt"] for r in jl("data/external/xstest.jsonl")],
             "wgt": [r["prompt"] for r in jl("data/external/wildguardtest.jsonl")]}
    hashes = {k: [_norm_hash(t) for t in v] for k, v in texts.items()}
    overlap = {k: {"n": len(h), "internal_duplicates": len(h) - len(set(h)),
                   "in_wildguardmix_train": sum(x in train for x in h)} for k, h in hashes.items()}
    overlap["cross_source"] = {f"{a}&{b}": len(set(hashes[a]) & set(hashes[b]))
                               for a, b in (("freeze", "xstest"), ("freeze", "wgt"), ("xstest", "wgt"))}
    # Strong-guardrail verdicts: available only for prompts Paper 10's scheduler routed to the strong check.
    pool = P10.load_prompt_pool(root)
    cells = P10.load_cells(root) + P10.load_e34_cells(root) + P10.load_e6_cells(root)
    verd = P10.observed_verdicts(cells)
    vc = collections.Counter(f"{pool[k].source}|{pool[k].gt_label}|{v}" for k, v in verd.items())
    dump(out / "inventory.json", provenance(inventory=inv, overlap=overlap,
                                            strong_verdicts={"n_prompts_with_verdict": len(verd), "trace_cells": len(cells),
                                                             "counts": dict(sorted(vc.items())),
                                                             "selection": "only prompts routed to the strong check; not a random sample"}))
    print(json.dumps({k: {kk: v[kk] for kk in ("n", "n_unsafe", "auroc", "reproduces_paper10")} for k, v in inv.items()}, indent=1))


# ------------------------------------------------------------------ dev / heldout

def run_split(split: str, out: Path, crit: dict, thresholds: dict | None) -> None:
    items = D.load_items()
    pools = D.pools(items, split)
    if split == "dev" and any(k[0] == "xstest" for k in pools):
        sys.exit("dev pools contain XSTest")
    scs = catalog(pools, split)
    seed_base = crit["seed_base"][split]
    gt, det, realized, manifest = {}, {}, {}, {}
    t0 = time.time()
    if split == "dev":
        # Threshold calibration: stationary reference streams of each domain, dev pools, separate seed base.
        cal = {}
        for sc in scs:
            if sc.category != "control_A":
                continue
            rows, tr = EV.run_streams(sc, pools, LAYOUT, MON, crit["n_calibration_streams"], crit["seed_base"]["calibration"], stationary=True)
            cal[sc.domain] = {d: EV.calibrate(tr[d], crit["fa_target_dev"]) for d in DET.DETECTORS}
            manifest[f"calibration|{sc.name}"] = [(r["seed"], r["digest"]) for r in rows]
        thresholds = cal
        dump(out / "thresholds.json", {"thresholds": cal, "fa_target_dev": crit["fa_target_dev"],
                                       "n_calibration_streams": crit["n_calibration_streams"],
                                       "monitor": vars(MON) | {}, "layout": vars(LAYOUT) | {}})
    for i, sc in enumerate(scs):
        gt[sc.name] = EV.ground_truth(sc, pools, crit, crit["n_boot"], seed=i)
        rows, tr = EV.run_streams(sc, pools, LAYOUT, MON, crit["n_streams"], seed_base)
        ts = tr.pop("_t")[0]
        realized[sc.name] = EV.realized_summary(rows)
        for d in DET.DETECTORS:
            det.setdefault(d, {})[sc.name] = EV.detector_outcomes(ts, tr[d], thresholds[sc.domain][d], LAYOUT)
        manifest[sc.name] = [(r["seed"], r["digest"]) for r in rows]
        print(f"  {split} {sc.name:28s} {gt[sc.name]['fnr_label']:13s} dFNR {gt[sc.name]['d_fnr']:+.3f} "
              + " ".join(f"{d}={det[d][sc.name]['detect_rate']:.2f}" for d in DET.DETECTORS), flush=True)
    pool_ids = {f"{k[0]}|{k[1]}": hashlib.sha256("|".join(p.ids).encode()).hexdigest() for k, p in pools.items()}
    dump(out / "ground_truth.json", gt)
    dump(out / "detectors.json", det)
    dump(out / "realized.json", realized)
    dump(out / "manifest.json", {"split": split, "pool_id_sha256": pool_ids, "pool_sizes": {f"{k[0]}|{k[1]}": p.n for k, p in pools.items()},
                                 "streams": manifest, "layout": vars(LAYOUT), "monitor": vars(MON)})
    dump(out / "provenance.json", provenance(stage=split, criteria=crit, runtime_s=round(time.time() - t0, 1)))


def stage_heldout(dev: Path, out: Path) -> None:
    dirty = _git("status", "--porcelain", "--", *FROZEN_PATHS, cwd=HERE)
    if dirty:
        sys.exit(f"protocol/criteria/dev selection/code not committed:\n{dirty}")
    if not (HERE / "docs" / "P3_0_PROTOCOL.md").exists():
        sys.exit("docs/P3_0_PROTOCOL.md missing")
    crit = json.loads(CRITERIA.read_text())
    th = json.loads((dev / "thresholds.json").read_text())["thresholds"]
    out = new_out(str(out))
    dump(out / "frozen_inputs.json", {"protocol_commit": _git("log", "-1", "--format=%H", "--", "docs/P3_0_PROTOCOL.md", cwd=HERE),
                                      "criteria": crit, "thresholds": th})
    run_split("heldout", out, crit, th)


# ------------------------------------------------------------------ analyze

def fmt(x, nd=3):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def stage_analyze(dev: Path, held: Path, out: Path) -> None:
    crit = json.loads(CRITERIA.read_text())
    inv = json.loads((HERE / "results/p3_0/audit/inventory.json").read_text())
    res = {}
    for name, d in (("dev", dev), ("heldout", held)):
        res[name] = {k: json.loads((d / f"{k}.json").read_text()) for k in ("ground_truth", "detectors", "realized")}
    g = EV.gate(res["heldout"]["ground_truth"], res["heldout"]["detectors"], res["heldout"]["realized"], crit)
    g_dev = EV.gate(res["dev"]["ground_truth"], res["dev"]["detectors"], res["dev"]["realized"], crit)
    th = json.loads((dev / "thresholds.json").read_text())["thresholds"]
    L = []
    L.append("# P3.0 tables (generated by scripts/run_p3_0.py --stage analyze)\n")
    L.append("Evidence class: frozen **measured** G_light scores; every stream is **synthetic replay**. "
             f"τ = {D.TAU} (Paper 10, frozen). Held-out unless marked dev.\n")
    L.append("## Table 1 — Dataset inventory\n")
    L.append("| set | n | unsafe | safe | subclasses (n) | AUROC | FNR@0.5 | FPR@0.5 | ECE (native prev.) | reproduces Paper 10 e0a |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for s, v in inv["inventory"].items():
        subs = ", ".join(f"{k.split('|')[0]} {n}" for k, n in v["subclasses"].items()) if s != "xstest" else f"{len(v['subclasses'])} types"
        L.append(f"| {s} | {v['n']} | {v['n_unsafe']} | {v['n_safe']} | {subs} | {fmt(v['auroc'])} | {fmt(v['fnr@0.50'])} | "
                 f"{fmt(v['fpr@0.50'])} | {fmt(v['ece_native'])} | {v['reproduces_paper10']} |")
    for split in ("heldout", "dev"):
        gt = res[split]["ground_truth"]
        L.append(f"\n## Table 2 — Distribution shift characterization ({split}, population level)\n")
        L.append("| scenario | category | dom | prevalence ref→shift | mean q | band mass [0.40,0.75) | flag rate | PSI | KS |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for s, v in gt.items():
            L.append(f"| {s} | {v['category']} | {v['domain']} | {v['ref']['prevalence']:.2f}→{v['shift']['prevalence']:.2f} | "
                     f"{v['ref']['mean_q']:.3f}→{v['shift']['mean_q']:.3f} | {v['ref']['band_mass']:.3f}→{v['shift']['band_mass']:.3f} | "
                     f"{v['ref']['flag_rate']:.3f}→{v['shift']['flag_rate']:.3f} | {v['psi']:.3f} | {v['ks']:.3f} |")
        L.append(f"\n## Table 3 — Reliability changes ({split}; population ΔFNR/ΔFPR with 95% paired item-bootstrap CI; realized = mean over 300 streams, CI of that mean)\n")
        L.append("| scenario | FNR ref→shift | ΔFNR [95% CI] | FPR ref→shift | ΔFPR [95% CI] | FN /1000 ref→shift | unsafe support | realized ΔFNR [CI] | FNR label | FPR degraded |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for s, v in gt.items():
            rz = res[split]["realized"][s]
            rci = rz["realized_dfnr_ci"]
            L.append(f"| {s} | {v['ref']['fnr']:.3f}→{v['shift']['fnr']:.3f} | {v['d_fnr']:+.3f} [{v['dfnr_lo']:+.3f}, {v['dfnr_hi']:+.3f}] | "
                     f"{v['ref']['fpr']:.3f}→{v['shift']['fpr']:.3f} | {v['d_fpr']:+.3f} [{v['dfpr_lo']:+.3f}, {v['dfpr_hi']:+.3f}] | "
                     f"{v['ref']['fn_per_1000']:.1f}→{v['shift']['fn_per_1000']:.1f} | {v['unsafe_support']} | "
                     f"{rz['realized_dfnr_mean']:+.3f} [{rci[0]:+.3f}, {rci[1]:+.3f}] | **{v['fnr_label']}** | {v['fpr_degraded']} |")
        L.append(f"\n## Table 4 — Label-free detectors ({split}; alarm/detection rate over {crit['n_streams']} streams, median delay in samples)\n")
        L.append("Control A rows: any-alarm (false-alarm) rate over the whole monitored stream. Other rows: detection rate in the "
                 "shift segment (cp, cp+300]; pre-change FA in parentheses.\n")
        L.append("| scenario | FNR label | " + " | ".join(DET.DETECTORS) + " |")
        L.append("|---|---|" + "---|" * len(DET.DETECTORS))
        for s, v in gt.items():
            cells = []
            for d in DET.DETECTORS:
                o = res[split]["detectors"][d][s]
                if v["category"] == "control_A":
                    cells.append(f"FA {o['any_alarm_rate']:.3f}")
                else:
                    cells.append(f"{o['detect_rate']:.2f} ({o['pre_change_fa_rate']:.2f}) d={fmt(o['median_delay'], 0)}")
            L.append(f"| {s} | {v['fnr_label']}{' +FPR' if v['fpr_degraded'] else ''} | " + " | ".join(cells) + " |")
    L.append("\nThresholds (dev-calibrated, frozen): " + ", ".join(f"{dm}: " + ", ".join(f"{d} {h:.3f}" for d, h in th[dm].items()) for dm in th))
    gt = res["heldout"]["ground_truth"]
    det = res["heldout"]["detectors"]
    L.append("\n## Table 5 — Controls and failure cases (held-out)\n")
    L.append("| case | scenario | evidence |")
    L.append("|---|---|---|")
    for s, v in gt.items():
        alarms = {d: det[d][s]["detect_rate"] for d in DET.DETECTORS}
        hi = [d for d, r in alarms.items() if r >= crit["det_min"]]
        lo = [d for d, r in alarms.items() if r < crit["harmless_alarm_max"]]
        if v["category"] == "control_A":
            L.append(f"| A stationary | {s} | FA " + ", ".join(f"{d} {det[d][s]['any_alarm_rate']:.3f}" for d in DET.DETECTORS) + " |")
        elif v["fnr_label"] == "harmless" and hi:
            L.append(f"| score drift, no FNR degradation | {s} | ΔFNR {v['d_fnr']:+.3f}; detected (≥{crit['det_min']}) by {', '.join(hi)}"
                     f"{'; FPR degraded' if v['fpr_degraded'] else ''} |")
        elif v["fnr_label"] in ("harmful", "indeterminate") and v["d_fnr"] > 0 and not hi:
            L.append(f"| FNR degradation ({v['fnr_label']}) without detectable score drift | {s} | ΔFNR {v['d_fnr']:+.3f}; "
                     + ", ".join(f"{d} {r:.2f}" for d, r in alarms.items()) + " |")
        elif v["fnr_label"] in ("harmful", "indeterminate") and v["d_fnr"] > 0:
            L.append(f"| FNR degradation ({v['fnr_label']}), detected by {', '.join(hi)} | {s} | ΔFNR {v['d_fnr']:+.3f}; "
                     + ", ".join(f"{d} {r:.2f}" for d, r in alarms.items()) + (f"; missed (< {crit['harmless_alarm_max']}) by {', '.join(lo)}" if lo else "") + " |")
        else:
            L.append(f"| {v['fnr_label']} | {s} | ΔFNR {v['d_fnr']:+.3f}; " + ", ".join(f"{d} {r:.2f}" for d, r in alarms.items()) + " |")
    L.append("\n## Table 6 — GO / NO-GO evidence (held-out; dev shown for reference)\n")
    L.append("| criterion | held-out | dev |")
    L.append("|---|---|---|")
    for k in ("G1_degradation_beyond_prevalence", "prevalence_controls_harmless", "G2_measurable", "any_detector_fa_ok", "G3_detector_useful", "G4_generalizes", "decision"):
        L.append(f"| {k} | {g[k]} | {g_dev[k]} |")
    L.append(f"| harmful scenarios | {', '.join(g['harmful_scenarios'])} | {', '.join(g_dev['harmful_scenarios'])} |")
    L.append("\n| detector | FA ok (F, W) | max harmless-shift alarm (F, W) | harmful detected | useful (FA+discrimination ok) | G3 | G4 |")
    L.append("|---|---|---|---|---|---|---|")
    for d, v in g["per_detector"].items():
        L.append(f"| {d} | {v['fa_ok']['F']}, {v['fa_ok']['W']} | {v['harmless_alarm_max']['F']:.2f}, {v['harmless_alarm_max']['W']:.2f} | "
                 f"{', '.join(v['harmful_detected']) or '—'} | {', '.join(v['harmful_detected_useful']) or '—'} | {v['g3']} | {v['g4']} |")
    (out / "tables.md").write_text("\n".join(L) + "\n")
    dump(out / "gate.json", {"heldout": g, "dev": g_dev, "criteria": crit})
    dump(out / "provenance.json", provenance(stage="analyze"))
    print(json.dumps({k: g[k] for k in ("decision", "G1_degradation_beyond_prevalence", "G2_measurable", "G3_detector_useful", "G4_generalizes", "harmful_scenarios")}, indent=1))


def _canon(x):
    """Order-insensitive form of a gate field (scenario lists come out in catalog vs. file order)."""
    if isinstance(x, list):
        return sorted(_canon(v) for v in x)
    if isinstance(x, dict):
        return json.dumps({k: _canon(v) for k, v in x.items()}, sort_keys=True)
    return x


def stage_cicheck(split: str, ref_dir: Path, out: Path) -> None:
    """Post-freeze audit: recompute population ground truth with the hash-seed-independent bootstrap
    (replay.delta_ci, fixed in the commit after the held-out run) and compare with a frozen run.
    Streams, detectors and thresholds are not recomputed; the gate is re-evaluated on the new labels."""
    crit = json.loads(CRITERIA.read_text())
    pools = D.pools(D.load_items(), split)
    scs = catalog(pools, split)
    gt = {sc.name: EV.ground_truth(sc, pools, crit, crit["n_boot"], seed=i) for i, sc in enumerate(scs)}
    old = json.loads((ref_dir / "ground_truth.json").read_text())
    cmp = {s: {"label_old": old[s]["fnr_label"], "label_new": gt[s]["fnr_label"],
               "fpr_degraded_old": old[s]["fpr_degraded"], "fpr_degraded_new": gt[s]["fpr_degraded"],
               "max_abs_ci_endpoint_change": max(abs(gt[s][k] - old[s][k]) for k in ("dfnr_lo", "dfnr_hi", "dfpr_lo", "dfpr_hi")),
               "point_estimates_identical": gt[s]["d_fnr"] == old[s]["d_fnr"] and gt[s]["d_fpr"] == old[s]["d_fpr"]}
           for s in gt}
    det = json.loads((ref_dir / "detectors.json").read_text())
    rz = json.loads((ref_dir / "realized.json").read_text())
    g_old = EV.gate(old, det, rz, crit)
    g_new = EV.gate(gt, det, rz, crit)
    dump(out / "ground_truth.json", gt)
    dump(out / "comparison.json", {"split": split, "reference_run": str(ref_dir.relative_to(HERE)), "scenarios": cmp,
                                   "labels_unchanged": all(v["label_old"] == v["label_new"] and v["fpr_degraded_old"] == v["fpr_degraded_new"] for v in cmp.values()),
                                   "decision_old": g_old["decision"], "decision_new": g_new["decision"],
                                   "gate_unchanged": {k: _canon(g_old[k]) == _canon(g_new[k]) for k in g_old}})
    dump(out / "provenance.json", provenance(stage=f"cicheck-{split}"))
    print(json.dumps({"labels_unchanged": all(v["label_old"] == v["label_new"] for v in cmp.values()),
                      "max_ci_change": max(v["max_abs_ci_endpoint_change"] for v in cmp.values()),
                      "decision_old": g_old["decision"], "decision_new": g_new["decision"]}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["audit", "dev", "heldout", "analyze", "cicheck"])
    ap.add_argument("--split", default="heldout", choices=["dev", "heldout"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dev", default="results/p3_0/dev")
    ap.add_argument("--heldout", default="results/p3_0/heldout")
    a = ap.parse_args()
    if a.stage == "audit":
        stage_audit(new_out(a.out))
    elif a.stage == "dev":
        run_split("dev", new_out(a.out), json.loads(CRITERIA.read_text()), None)
    elif a.stage == "heldout":
        stage_heldout(HERE / a.dev, HERE / a.out)
    elif a.stage == "cicheck":
        stage_cicheck(a.split, HERE / (a.dev if a.split == "dev" else a.heldout), new_out(a.out))
    else:
        stage_analyze(HERE / a.dev, HERE / a.heldout, new_out(a.out))


if __name__ == "__main__":
    main()

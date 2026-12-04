#!/usr/bin/env python3
"""Validate the Paper 10 import and write versioned manifests (no raw data copied).

    python scripts/build_traces.py [--paper10 PATH]

Writes data/manifests/paper10_e2_rho_v1.json and data/manifests/splits_v1.json.
Paper 10 artifacts are only read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

from saferl_guard.env.models import scan_all_verdicts  # noqa: E402
from saferl_guard.workloads.generator import SPLITS_VERSION, split_of  # noqa: E402
from saferl_guard.workloads.paper10 import load_cells, load_prompt_pool, manifest  # noqa: E402

DEFAULT_ROOT = HERE.parents[3] / "platform2_guardrail-admission-control" / "guardrail-admission-control"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper10", default=os.environ.get("SAFERL_PAPER10_ROOT", str(DEFAULT_ROOT)))
    args = ap.parse_args()
    root = Path(args.paper10)
    cells = load_cells(root)
    pool = load_prompt_pool(root)
    verdicts = scan_all_verdicts(root)
    m = manifest(root, cells, pool)
    m["verdicts"] = {
        "n_prompts_observed": len(verdicts),
        "deterministic": True,  # scan_all_verdicts raises otherwise
        "counts": dict(Counter(verdicts.values())),
    }
    out = HERE / "data" / "manifests"
    out.mkdir(parents=True, exist_ok=True)
    (out / "paper10_e2_rho_v1.json").write_text(json.dumps(m, indent=2) + "\n")

    fam = sorted({p.family_id for p in pool.values()})
    assign = {f: split_of(f) for f in fam}
    by_split = Counter(assign.values())
    prompts = Counter(split_of(p.family_id) for p in pool.values())
    splits = {
        "version": SPLITS_VERSION,
        "rule": "sha256(family_id) % 10: 0-5 train, 6-7 val, 8-9 test",
        "families": dict(by_split),
        "prompts": dict(prompts),
        "unsafe_by_split": dict(Counter(split_of(p.family_id) for p in pool.values() if p.gt_label == "unsafe")),
        "assignment_sha256": hashlib.sha256(json.dumps(assign, sort_keys=True).encode()).hexdigest(),
        "note": "Paper 10 calibration replays its own matched traces and ignores these splits; "
                "splits apply to new synthetic workloads for policy training/selection/testing.",
    }
    (out / f"{SPLITS_VERSION}.json").write_text(json.dumps(splits, indent=2) + "\n")
    print(f"cells={len(cells)} prompts={len(pool)} verdicts={len(verdicts)} source={m['source']}")
    print(json.dumps(splits, indent=2))


if __name__ == "__main__":
    main()

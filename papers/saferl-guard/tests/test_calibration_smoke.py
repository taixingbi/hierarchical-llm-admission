"""Baseline replay / calibration smoke test against the real Paper 10 artifacts.

Skipped when the Paper 10 checkout is not present (set SAFERL_PAPER10_ROOT).
"""

import json
from collections import defaultdict

import pytest

from conftest import PAPER10_ROOT
from saferl_guard.metrics.core import from_trace, median_iqr, summarize

pytestmark = pytest.mark.skipif(not (PAPER10_ROOT / "results" / "e2").is_dir(), reason="Paper 10 checkout not found")


def test_source_descends_from_camera_ready_and_traces_unchanged():
    """Paper 10 HEAD may move on (platform work), but only past the camera-ready commit,
    with a clean tree, and with every imported trace byte-identical to the manifest."""
    from pathlib import Path

    from saferl_guard.workloads.paper10 import git_provenance, verify_manifest

    prov = git_provenance(PAPER10_ROOT)
    assert prov["camera_ready_is_ancestor"], prov
    assert not prov["code_dirty"]
    manifest = Path(__file__).resolve().parents[1] / "data" / "manifests" / "paper10_e2_rho_v1.json"
    assert verify_manifest(PAPER10_ROOT, manifest) == []


def test_metrics_reproduce_paper10_published_tables_exactly():
    """Our adapter + metrics on Paper 10 raw jsonl == Paper 10's own metrics.json."""
    from saferl_guard.workloads.paper10 import load_cells

    cells = [c for c in load_cells(PAPER10_ROOT) if c.policy == "proposed"]
    ours = defaultdict(list)
    for c in cells:
        ours[(c.experiment, c.rho, c.mix_a)].append(summarize([from_trace(r) for r in c.records], 120.0))

    checked = 0
    for exp, rho_key in (("e2", None), ("sweep_rho", "rho")):
        pub = json.loads((PAPER10_ROOT / "results" / exp / "metrics.json").read_text())["pooled"]
        for p in pub:
            if p.get("policy", "proposed") != "proposed":
                continue
            rho = p[rho_key] if rho_key else 0.4
            s = ours[(exp, rho, p["mix_a"])]
            assert median_iqr([x["safe_slo_goodput"] for x in s])["median"] == pytest.approx(p["safe_slo_goodput"]["median"])
            assert median_iqr([x["by_tenant"]["B"]["safe_slo_goodput"] for x in s])["median"] == pytest.approx(p["g_safe_b"]["median"])
            assert sum(x["by_tenant"]["B"]["n_need"] for x in s) == p["n_need_b"]
            assert sum(x["by_tenant"]["B"]["n_checked"] for x in s) == p["n_checked_b"]
            assert sum(x["scheduler_bypass"] for x in s) == 0
            checked += 1
    assert checked == 10


def test_fixed_reservation_sim_passes_calibration_gates():
    from saferl_guard.evaluation.calibration import run_calibration

    r = run_calibration(PAPER10_ROOT, seeds=2)
    for mode in ("observed", "blind"):
        assert r["gates"][mode]["all_pass"], r["gates"][mode]

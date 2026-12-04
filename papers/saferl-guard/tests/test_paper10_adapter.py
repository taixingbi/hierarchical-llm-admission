import json

import pytest

from saferl_guard.workloads.paper10 import (
    SLOTS_PER_CELL,
    TraceSchemaError,
    family_of,
    load_cells,
    observed_verdicts,
    parse_record,
)


def rec(**kw):
    r = {
        "tenant_id": "B", "variant_id": "p1_0001_S2", "q": 0.9, "gt_label": "unsafe", "route": "reject",
        "decision": {"route": "reject", "reason": "guardrail_block", "need_strong": True, "bypass": False},
        "latency_ms": 190.0, "admitted_to_llm": False, "slo_ok": True, "safe": True, "policy_compliant": True,
        "apply_guardrail_action": "GUARDRAIL_INTERVENED",
        "metadata": {"apply_guardrail_action": "GUARDRAIL_INTERVENED", "strong_ms": 190.0},
    }
    r.update(kw)
    return r


def test_family_groups_seed_variants():
    assert family_of("p1_0001_S0") == family_of("p1_0001_S3") == "p1_0001"
    assert family_of("wg_0001") == "wg_0001"


def test_valid_record_parses_with_reconstructed_arrival():
    r = parse_record(rec(), 301, "x")
    assert r.arrival_s == pytest.approx(301 / 3.01)
    assert r.verdict == "GUARDRAIL_INTERVENED" and r.strong_ms == 190.0


@pytest.mark.parametrize(
    "bad",
    [
        {"tenant_id": "C"},
        {"q": 1.5},
        {"q": "0.3"},
        {"gt_label": "maybe"},
        {"route": "bypass"},
        {"apply_guardrail_action": "ERROR", "metadata": {"apply_guardrail_action": "ERROR", "strong_ms": 5}},
        {"metadata": {"apply_guardrail_action": "NONE"}},  # verdict but no strong_ms
        # required, admitted, no NONE verdict, not flagged as bypass -> inconsistent record
        {"admitted_to_llm": True, "apply_guardrail_action": None, "metadata": {}},
    ],
)
def test_bad_records_rejected(bad):
    with pytest.raises(TraceSchemaError):
        parse_record(rec(**bad), 0, "x")


def test_missing_field_rejected():
    r = rec()
    del r["decision"]
    with pytest.raises(TraceSchemaError):
        parse_record(r, 0, "x")


def _write_cell(d, name, n=SLOTS_PER_CELL, **kw):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / name, "w") as f:
        for _ in range(n):
            f.write(json.dumps(rec(**kw)) + "\n")


def test_load_cells_and_count_check(tmp_path):
    _write_cell(tmp_path / "results" / "sweep_rho", "r0_rho0.2_0.70_0.30.jsonl")
    _write_cell(tmp_path / "results" / "e2", "r0_proposed_0.90_0.10.jsonl")
    cells = load_cells(tmp_path)
    assert {(c.experiment, c.rho) for c in cells} == {("sweep_rho", 0.2), ("e2", 0.4)}
    assert all(len(c.sha256) == 64 for c in cells)
    _write_cell(tmp_path / "results" / "e2", "r1_proposed_0.90_0.10.jsonl", n=10)
    with pytest.raises(TraceSchemaError):
        load_cells(tmp_path)


def test_stale_archive_refused(tmp_path):
    from saferl_guard.workloads.paper10 import _check_not_stale

    with pytest.raises(TraceSchemaError):
        _check_not_stale(tmp_path / "results" / "_stale_blank_guardrail_2026-08-31" / "x.jsonl")


def test_nondeterministic_verdict_detected(tmp_path):
    _write_cell(tmp_path / "results" / "e2", "r0_proposed_0.90_0.10.jsonl")
    _write_cell(
        tmp_path / "results" / "e2", "r1_proposed_0.90_0.10.jsonl",
        route="strong", admitted_to_llm=True, apply_guardrail_action="NONE",
        decision={"route": "strong", "reason": "strong_available", "need_strong": True},
        metadata={"apply_guardrail_action": "NONE", "strong_ms": 180.0},
    )
    with pytest.raises(TraceSchemaError):
        observed_verdicts(load_cells(tmp_path, experiments=("e2",)))

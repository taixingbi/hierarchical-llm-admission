"""P1.5 workload generator: deterministic replay, valid properties, split/pattern separation."""

from __future__ import annotations

import numpy as np
import pytest

from saferl_guard.workloads import p15_catalog as C
from saferl_guard.workloads.scenarios import (
    PROFILES,
    Phase,
    Scenario,
    curve_at,
    generate_scenario,
    stratum,
    trace_sha256,
    trace_summary,
)

FIELDS = {"request_id", "t_s", "tenant", "q", "stratum", "required", "deadline_ms", "variant_id", "gt_label",
          "s_variant", "scenario", "family", "phase", "seed", "split"}


@pytest.fixture
def pool(small_pool):
    return list(small_pool.values())


def test_catalog_covers_seven_families_and_ids_unique():
    cat = C.catalog()
    fams = {s.family for s in cat} | {C.w7_instance("val", 1).family}
    assert {"W1", "W2", "W3", "W4", "W5", "W6", "W7"} <= fams
    ids = [s.sid for s in cat]
    assert len(ids) == len(set(ids))
    for s in cat:
        starts = [p.t_start for p in s.phases]
        assert starts == sorted(starts) and starts[0] == 0.0 and starts[-1] < s.duration_s
        assert s.hypothesis and s.source and s.bottleneck, s.sid


def test_deterministic_replay_and_seed_sensitivity(pool):
    for sc in C.catalog()[:6] + [C.w7_instance("test", 2100)]:
        r1, a = generate_scenario(sc, pool, 7, "val")
        r2, b = generate_scenario(sc, pool, 7, "val")
        assert trace_sha256(a) == trace_sha256(b) and r1 == r2
        _, c = generate_scenario(sc, pool, 8, "val")
        assert trace_sha256(a) != trace_sha256(c)


def test_records_complete_and_scores_never_altered(pool, small_pool, tenants):
    sc = C.by_id()["W2-quadrants"]
    reqs, recs = generate_scenario(sc, pool, 3, "test")
    assert recs and all(FIELDS <= set(r) for r in recs)
    times = [r["t_s"] for r in recs]
    assert times == sorted(times) and 0 <= times[0] and times[-1] < sc.duration_s
    for req, r in zip(reqs, recs):
        p = small_pool[r["variant_id"]]
        assert req.q == p.q == r["q"] and req.gt_label == p.gt_label == r["gt_label"]
        assert r["required"] == tenants[r["tenant"]].requires_strong(r["q"])
        assert r["deadline_ms"] == tenants[r["tenant"]].slo_ms
        assert r["stratum"] == ("low", "mid", "high")[stratum(r["q"])]
        assert r["phase"] == sc.phase_of(r["t_s"]) and r["seed"] == 3


def test_risk_profile_moves_required_demand_in_the_intended_direction(pool):
    sc = Scenario("t", "W2", "t", duration_s=600.0, mix_a=((0.0, 0.5),),
                  risk_a=((0.0, PROFILES["high"]), (300.0, PROFILES["high"]), (300.0, PROFILES["low"]), (600.0, PROFILES["low"])),
                  risk_b=((0.0, PROFILES["low"]), (300.0, PROFILES["low"]), (300.0, PROFILES["high"]), (600.0, PROFILES["high"])),
                  phases=(Phase("p1", 0.0), Phase("p2", 300.0)))
    _, recs = generate_scenario(sc, pool, 1)
    s = trace_summary(sc, recs)["phases"]
    assert s["p1"]["required_share_b"] < 0.3 < 0.8 < s["p2"]["required_share_b"]


def test_total_rate_fixed_under_mix_shift(pool):
    sc = C.by_id()["W1-abrupt"]
    n = [len(generate_scenario(sc, pool, s)[1]) for s in range(20)]
    expected = 3.01 * sc.duration_s
    assert abs(np.mean(n) - expected) < 4 * np.sqrt(expected / 20)
    _, recs = generate_scenario(sc, pool, 0)
    summ = trace_summary(sc, recs)["phases"]
    assert summ["P1"]["A"]["n"] > summ["P1"]["B"]["n"] and summ["P5"]["B"]["n"] > summ["P5"]["A"]["n"]


def test_bursts_raise_only_the_bursting_tenant(pool):
    sc = C.by_id()["W3-burstB"]
    a_in = b_in = a_out = b_out = 0
    for s in range(10):
        _, recs = generate_scenario(sc, pool, s)
        for r in recs:
            inb = 60 <= r["t_s"] < 80 or 160 <= r["t_s"] < 180
            if r["tenant"] == "B":
                b_in += inb; b_out += not inb
            else:
                a_in += inb; a_out += not inb
    assert b_in / 40 > 2.5 * b_out / 200  # x4 burst, rate per second
    assert abs(a_in / 40 - a_out / 200) < 0.5 * a_out / 200


def test_curve_steps_and_ramps():
    c = ((0.0, 1.0), (10.0, 1.0), (10.0, 3.0), (20.0, 3.0))
    assert curve_at(c, 9.99) == 1.0 and curve_at(c, 10.0) == 3.0 and curve_at(c, 50) == 3.0
    r = ((0.0, 0.0), (10.0, 10.0))
    assert curve_at(r, 5.0) == pytest.approx(5.0)


def test_w7_patterns_and_seeds_are_held_out():
    tv = [C.w7_instance(sp, s) for sp in ("train", "val") for s in C.SEEDS[sp]]
    te = [C.w7_instance("test", s) for s in C.W7_TEST_SEEDS]
    assert all(1 <= x.params["n_changes"] <= 3 for x in tv)
    assert all(4 <= x.params["n_changes"] <= 6 for x in te)
    assert {x.generator for x in tv} == {"W7_TRAINVAL"} and {x.generator for x in te} == {"W7_TEST"}
    all_seeds = [set(C.SEEDS["train"]), set(C.SEEDS["val"]), set(C.SEEDS["test"]) | set(C.W7_TEST_SEEDS)]
    for i in range(3):
        for j in range(i + 1, 3):
            assert not all_seeds[i] & all_seeds[j]
    p1 = set(range(3000, 3008)) | set(range(1000, 1005)) | set(range(2000, 2010))
    assert not p1 & set().union(*all_seeds)
    # test mixes reach outside the train/val range at least once
    lo, hi = C.W7_TRAINVAL["mix_range"]
    assert any(v < lo or v > hi for x in te for _, v in x.mix_a)


def test_w7_instance_is_deterministic():
    assert C.w7_instance("test", 2105).spec_sha256() == C.w7_instance("test", 2105).spec_sha256()
    assert C.w7_instance("test", 2105).spec_sha256() != C.w7_instance("val", 2105).spec_sha256()


def test_spec_hash_ignores_documentation_only():
    sc = C.by_id()["CTRL-ref"]
    import dataclasses
    assert dataclasses.replace(sc, hypothesis="other").spec_sha256() == sc.spec_sha256()
    assert dataclasses.replace(sc, bg_rps=0.3).spec_sha256() != sc.spec_sha256()

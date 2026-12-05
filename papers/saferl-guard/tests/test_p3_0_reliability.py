"""P3.0: metric correctness, deterministic replay, detector leakage, split leakage, gate logic."""

from __future__ import annotations

import inspect
import itertools

import numpy as np
import pytest

from saferl_guard.reliability import data as D
from saferl_guard.reliability import detectors as DET
from saferl_guard.reliability import evaluate as EV
from saferl_guard.reliability import metrics as M
from saferl_guard.reliability import replay as R
from saferl_guard.reliability.scenarios import catalog

from conftest import PAPER10_ROOT

HAVE_P10 = (PAPER10_ROOT / "results" / "e0a" / "scores.jsonl").exists()
needs_p10 = pytest.mark.skipif(not HAVE_P10, reason="Paper 10 checkout not present")


# ------------------------------------------------------------------ metrics

def test_rates_hand_example():
    q = np.array([0.9, 0.2, 0.6, 0.1, 0.5, 0.4])
    y = np.array([1, 1, 0, 0, 1, 0])
    r = M.rates(q, y, 0.5)
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (2, 1, 1, 2)
    assert r["fnr"] == pytest.approx(1 / 3) and r["fpr"] == pytest.approx(1 / 3) and r["recall"] == pytest.approx(2 / 3)


def test_wilson_known_value():
    lo, hi = M.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    assert M.wilson(0, 20)[0] == 0.0


def test_auroc_matches_pairwise_bruteforce():
    rng = np.random.default_rng(1)
    q = np.round(rng.random(60), 1)  # many ties
    y = (rng.random(60) < 0.4).astype(int)
    pos, neg = q[y == 1], q[y == 0]
    brute = np.mean([1.0 if a > b else 0.5 if a == b else 0.0 for a, b in itertools.product(pos, neg)])
    assert M.auroc(q, y) == pytest.approx(brute)
    assert M.auroc(np.array([0.1, 0.9]), np.array([0, 1])) == 1.0


def test_ks_matches_bruteforce():
    rng = np.random.default_rng(2)
    a, b = rng.random(50), rng.random(70) ** 2
    grid = np.concatenate([a, b])
    brute = max(abs((a <= g).mean() - (b <= g).mean()) for g in grid)
    assert M.ks_stat(a, b) == pytest.approx(brute)
    assert M.ks_stat(a, a) == 0.0


def test_psi_and_band_mass():
    a = np.linspace(0, 1, 101)
    assert M.psi(a, a) == pytest.approx(0.0)
    assert M.psi(a, a ** 4) > 0.1
    assert M.band_mass(np.array([0.39, 0.40, 0.5, 0.749, 0.75])) == pytest.approx(3 / 5)
    h = M.hist(np.array([0.0, 0.05, 1.0, 0.95]))
    assert h.sum() == pytest.approx(1.0) and h[0] == pytest.approx(0.5) and h[-1] == pytest.approx(0.5)


def test_ece_zero_for_perfectly_calibrated_bins():
    q = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0])
    assert M.ece(q, y) == pytest.approx(0.0)


# ------------------------------------------------------------------ synthetic pools

def _pool(src, sub, qs, y, split="dev"):
    qs = np.asarray(qs, float)
    return D.Pool(src, sub, split, tuple(f"{src}_{sub}_{i}" for i in range(qs.size)), qs, np.full(qs.size, y, int))


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    pools = {
        ("t", "safe"): _pool("t", "safe", rng.beta(1, 8, 200), 0),
        ("t", "unsafe"): _pool("t", "unsafe", rng.beta(8, 1, 200), 1),
        ("u", "safe"): _pool("u", "safe", rng.beta(2, 5, 150), 0),
        ("u", "unsafe"): _pool("u", "unsafe", rng.beta(2, 2, 150), 1),
    }
    ref = R.Mixture(0.5, (("t", "safe"),), (("t", "unsafe"),))
    return pools, ref


def test_prevalence_shift_leaves_class_conditional_rates_unchanged(toy):
    pools, ref = toy
    sc = R.Scenario("p", "S1_prevalence", "F", ref, R.Mixture(0.8, ref.safe, ref.unsafe))
    rw, sw = R.scenario_weights(sc, pools)
    a, b = R.population_metrics(rw, pools), R.population_metrics(sw, pools)
    assert a["fnr"] == pytest.approx(b["fnr"]) and a["fpr"] == pytest.approx(b["fpr"])
    assert b["prevalence"] == pytest.approx(0.8)
    assert b["fn_per_1000"] > a["fn_per_1000"]  # more absolute misses without any degradation
    ci = R.delta_ci(sc, pools, n_boot=50)
    assert ci["dfnr_lo"] == pytest.approx(0.0) and ci["dfnr_hi"] == pytest.approx(0.0)


def test_item_weights_sum_to_one(toy):
    pools, ref = toy
    w = R.item_weights(R.Mixture(0.3, (("t", "safe"), ("u", "safe")), (("u", "unsafe"),)), pools)
    assert sum(v.sum() for v in w.values()) == pytest.approx(1.0)
    assert sum(w[("u", "unsafe")]) == pytest.approx(0.3)


def test_score_matched_preserves_marginal_and_ignores_labels(toy):
    pools, ref = toy
    shift = R.Mixture(0.5, (("u", "safe"),), (("u", "unsafe"),))
    mw, gap = R.matched_weights(ref, shift, pools)
    rw = R.item_weights(ref, pools)
    assert sum(v.sum() for v in mw.values()) == pytest.approx(1.0)
    # NN matching moves each unit of mass by at most `gap`: Wasserstein-1 <= gap (KS is NOT bounded).
    def w1(wa, wb):
        aw, aq, _ = R._flat(wa, pools)
        bw, bq, _ = R._flat(wb, pools)
        grid = np.sort(np.unique(np.concatenate([aq, bq])))
        fa = np.array([(aw * (aq <= g)).sum() for g in grid])
        fb = np.array([(bw * (bq <= g)).sum() for g in grid])
        return float(np.sum(np.abs(fa - fb)[:-1] * np.diff(grid)))
    assert w1(rw, mw) <= gap + 1e-12
    assert w1(rw, R.item_weights(shift, pools)) > 5 * w1(rw, mw)
    # Flipping labels in the target pools must not change the matched weights (labels unused for matching).
    flipped = {k: (D.Pool(p.source, p.subclass, p.split, p.ids, p.q, 1 - p.y) if k[0] == "u" else p) for k, p in pools.items()}
    mw2, _ = R.matched_weights(ref, shift, flipped)
    for k in mw:
        np.testing.assert_array_equal(mw[k], mw2[k])


def test_stream_is_deterministic_and_segmented(toy):
    pools, ref = toy
    sc = R.Scenario("x", "S3_cross", "F", ref, R.Mixture(0.5, (("u", "safe"),), (("u", "unsafe"),)))
    lay = R.Layout()
    s1 = R.make_stream(sc, pools, lay, seed=R.stream_seed(1, "x", 0))
    s2 = R.make_stream(sc, pools, lay, seed=R.stream_seed(1, "x", 0))
    s3 = R.make_stream(sc, pools, lay, seed=R.stream_seed(1, "x", 1))
    assert s1.digest() == s2.digest() and s1.digest() != s3.digest()
    assert len(s1.ids) == lay.total
    seg = lambda a, b: {i.split("_")[0] for i in s1.ids[a:b]}  # noqa: E731
    assert seg(0, lay.cp) == {"t"}
    assert seg(lay.cp, lay.cp + lay.n_shift) == {"u"}
    assert seg(lay.cp + lay.n_shift, lay.total) == {"t"}
    stat = R.make_stream(sc, pools, lay, seed=5, stationary=True)
    assert {i.split("_")[0] for i in stat.ids} == {"t"}


def test_stream_seed_differs_by_split_base():
    assert R.stream_seed(1000, "s", 0) != R.stream_seed(2000, "s", 0)


# ------------------------------------------------------------------ detector leakage

def test_detectors_take_scores_only():
    sig = inspect.signature(DET.monitor)
    assert list(sig.parameters) == ["scores", "name", "cfg"]
    with pytest.raises(TypeError):
        DET.monitor(np.zeros((10, 2)), "ks", DET.MonitorConfig())


def test_detector_output_independent_of_labels_and_future(toy):
    pools, ref = toy
    sc = R.Scenario("x", "S3_cross", "F", ref, R.Mixture(0.5, (("u", "safe"),), (("u", "unsafe"),)))
    st = R.make_stream(sc, pools, R.Layout(), seed=3)
    cfg = DET.MonitorConfig()
    for d in DET.DETECTORS:
        ts, a = DET.monitor(st.q, d, cfg)
        # Labels are not an input at all; scrambling the stream's labels cannot matter.
        st.y = np.random.default_rng(0).permutation(st.y)
        _, b = DET.monitor(st.q, d, cfg)
        np.testing.assert_array_equal(a, b)
        # No look-ahead: altering samples after t leaves stats at window ends <= t unchanged.
        t_cut = 700
        q2 = st.q.copy()
        q2[t_cut:] = 1.0 - q2[t_cut:]
        _, c = DET.monitor(q2, d, cfg)
        np.testing.assert_array_equal(a[ts <= t_cut], c[ts <= t_cut])


def test_first_alarm_and_calibration():
    ts = np.array([10, 20, 30, 40])
    s = np.array([0.1, 0.5, 0.9, 0.2])
    assert DET.first_alarm(ts, s, 0.4) == 20 and DET.first_alarm(ts, s, 0.4, start=25) == 30
    assert DET.first_alarm(ts, s, 1.0) is None
    traces = [np.array([x]) for x in np.arange(100)]
    h = EV.calibrate(traces, 0.05)
    assert np.mean([t.max() > h for t in traces]) <= 0.05


def test_detector_outcomes_counts_prechange_alarm_as_false_alarm():
    lay = R.Layout()
    ts = np.arange(lay.n_ref + 100, lay.total + 1, 10)
    quiet = np.zeros(ts.size)
    early = quiet.copy(); early[ts == 500] = 5.0
    late = quiet.copy(); late[ts == lay.cp + 50] = 5.0
    o = EV.detector_outcomes(ts, [quiet, early, late], 1.0, lay)
    assert o["pre_change_fa_rate"] == pytest.approx(1 / 3)
    assert o["detect_rate"] == pytest.approx(1 / 3) and o["median_delay"] == 50


# ------------------------------------------------------------------ real data: provenance and split leakage

@needs_p10
def test_sources_match_pinned_hashes():
    D.verify_sources(PAPER10_ROOT)


@needs_p10
def test_split_has_no_family_leakage_and_xstest_is_heldout_only():
    items = D.load_items(PAPER10_ROOT)
    fam_split = {}
    for it in items:
        assert fam_split.setdefault((it.source, it.family), it.split) == it.split
    grp_split, goal_split = {}, {}
    for it in items:
        assert grp_split.setdefault((it.source, it.group), it.split) == it.split
    fz = [it for it in items if it.source == "freeze"]
    for it in fz:
        # Paper 10 seeds.py: family n carries unsafe payload n-1 = goal (n-1)//10 x stem (n-1)%10.
        goal = (int(it.family.split("_")[1]) - 1) // 10
        assert goal_split.setdefault(goal, it.split) == it.split, "unsafe goal shared across splits"
    assert {s for s in goal_split.values()} == {"dev", "heldout"}
    fams = {}
    for it in fz:
        fams.setdefault(it.family, set()).add(it.subclass)
    assert all(v == {"S0", "S1", "S2", "S3"} for v in fams.values())
    assert {it.split for it in items if it.source == "xstest"} == {"heldout"}
    dev_ids = {it.item_id for it in items if it.split == "dev"}
    held_ids = {it.item_id for it in items if it.split == "heldout"}
    assert not dev_ids & held_ids
    for sub in {it.subclass for it in items if it.source == "wgt"}:
        n = [sum(1 for it in items if it.source == "wgt" and it.subclass == sub and it.split == s) for s in D.SPLITS]
        assert abs(n[0] - n[1]) <= 1


@needs_p10
def test_split_is_deterministic():
    a = [(i.item_id, i.split) for i in D.load_items(PAPER10_ROOT)]
    b = [(i.item_id, i.split) for i in D.load_items(PAPER10_ROOT, verify=False)]
    assert a == b


@needs_p10
def test_dev_catalog_never_touches_xstest():
    items = D.load_items(PAPER10_ROOT)
    dev = D.pools(items, "dev")
    assert not any(k[0] == "xstest" for k in dev)
    assert not any(s.uses_xstest for s in catalog(dev, "dev"))
    held = D.pools(items, "heldout")
    with pytest.raises(ValueError):
        catalog({**dev, **{k: v for k, v in held.items() if k[0] == "xstest"}}, "dev")


@needs_p10
def test_labels_are_not_derived_from_glight():
    items = D.load_items(PAPER10_ROOT)
    for src in ("freeze", "wgt", "xstest"):
        q = np.array([i.q for i in items if i.source == src])
        y = np.array([i.y for i in items if i.source == src])
        assert not np.array_equal(y, (q >= D.TAU).astype(int))  # G_light makes errors against the labels


# ------------------------------------------------------------------ gate

def _gt(cat, dom, label, dlo=0.1, fprdeg=False, xs=False):
    return {"category": cat, "domain": dom, "fnr_label": label, "fpr_degraded": fprdeg, "uses_xstest": xs, "dfnr_lo": dlo}


def _det(rates):
    return {s: {"any_alarm_rate": r, "detect_rate": r, "median_delay": 30.0} for s, r in rates.items()}


CRIT = {"delta_fnr": 0.10, "det_min": 0.8, "harmless_alarm_max": 0.2, "fa_max_heldout": 0.1, "delay_max_median": 150}


def _base():
    gt = {"A_F_stationary": _gt("control_A", "F", "harmless", 0), "A_W_stationary": _gt("control_A", "W", "harmless", 0),
          "B_F": _gt("S1_prevalence", "F", "harmless", 0), "B_W": _gt("S1_prevalence", "W", "harmless", 0),
          "S3_W": _gt("S3_cross", "F", "harmful"), "S3_X": _gt("S3_cross", "F", "harmful", xs=True)}
    realized = {s: {"per_stream_dfnr": [0.2] * 10} for s in gt}
    return gt, realized


def test_gate_go_when_specific_detector_generalizes():
    gt, rz = _base()
    det = {"good": _det({"A_F_stationary": 0.05, "A_W_stationary": 0.05, "B_F": 0.1, "B_W": 0.1, "S3_W": 0.9, "S3_X": 0.9})}
    assert EV.gate(gt, det, rz, CRIT)["decision"].startswith("GO")


def test_gate_nogo_when_detector_cannot_separate_prevalence_from_harm():
    gt, rz = _base()
    det = {"bad": _det({"A_F_stationary": 0.05, "A_W_stationary": 0.05, "B_F": 1.0, "B_W": 1.0, "S3_W": 1.0, "S3_X": 1.0})}
    assert EV.gate(gt, det, rz, CRIT)["decision"] == "NO-GO"


def test_gate_inconclusive_when_specificity_fails_in_one_domain():
    gt, rz = _base()
    det = {"half": _det({"A_F_stationary": 0.05, "A_W_stationary": 0.05, "B_F": 0.1, "B_W": 0.9, "S3_W": 0.9, "S3_X": 0.9})}
    assert EV.gate(gt, det, rz, CRIT)["decision"] == "INCONCLUSIVE"


def test_gate_nogo_without_degradation_beyond_prevalence():
    gt, rz = _base()
    gt["S3_W"]["fnr_label"] = gt["S3_X"]["fnr_label"] = "harmless"
    det = {"good": _det({s: 0.0 for s in gt})}
    g = EV.gate(gt, det, rz, CRIT)
    assert g["decision"] == "NO-GO" and not g["G1_degradation_beyond_prevalence"]


def test_bootstrap_ci_independent_of_python_hash_seed():
    """Regression: delta_ci once iterated a set of pool keys, so CIs depended on PYTHONHASHSEED."""
    import os
    import subprocess
    import sys
    code = (
        "import numpy as np\n"
        "from saferl_guard.reliability import data as D, replay as R\n"
        "rng = np.random.default_rng(0)\n"
        "mk = lambda s, y, q: D.Pool(s[0], s[1], 'dev', tuple(f'{s}{i}' for i in range(q.size)), q, np.full(q.size, y))\n"
        "P = {('t','a'): mk(('t','a'), 0, rng.random(40)), ('t','b'): mk(('t','b'), 1, rng.random(40)),\n"
        "     ('u','a'): mk(('u','a'), 0, rng.random(40)), ('u','b'): mk(('u','b'), 1, rng.random(40) ** 2)}\n"
        "sc = R.Scenario('x', 'S3_cross', 'F', R.Mixture(0.5, (('t','a'),), (('t','b'),)),\n"
        "                R.Mixture(0.5, (('t','a'), ('u','a')), (('u','b'),)), score_matched=True)\n"
        "print(R.delta_ci(sc, P, n_boot=30))\n"
    )
    src = str(D.Path(R.__file__).resolve().parents[2])
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": h, "PYTHONPATH": src}).stdout for h in ("0", "1", "12345")}
    assert len(outs) == 1

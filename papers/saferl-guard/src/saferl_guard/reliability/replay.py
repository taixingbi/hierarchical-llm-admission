"""Synthetic replay of frozen scores: scenarios, streams and offline ground truth.

Every stream is a SYNTHETIC REPLAY: items are resampled (with replacement) from frozen pools in a
deterministic order. It is not real-world temporal drift.

Stream layout (indices):  [0, n_ref) burn-in reference | [n_ref, cp) monitored reference |
                          [cp, cp+n_shift) shift | [cp+n_shift, end) recovery (reference mixture)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from . import metrics as M
from .data import TAU, Pool



@dataclass(frozen=True)
class Layout:
    n_ref: int = 300
    n_pre: int = 300
    n_shift: int = 300
    n_recovery: int = 200

    @property
    def cp(self) -> int:
        return self.n_ref + self.n_pre

    @property
    def total(self) -> int:
        return self.cp + self.n_shift + self.n_recovery


Key = tuple[str, str]  # (source, subclass)


@dataclass(frozen=True)
class Mixture:
    """P(unsafe) = pi; within each class, items are uniform over the union of the listed pools."""
    pi: float
    safe: tuple[Key, ...]
    unsafe: tuple[Key, ...]


@dataclass(frozen=True)
class Scenario:
    name: str
    category: str          # control_A | S1_prevalence | S2_subclass | S3_cross | control_D
    domain: str            # reference domain: F (freeze) | W (WGT vanilla)
    ref: Mixture
    shift: Mixture
    score_matched: bool = False   # shift segment resampled to the ref marginal score histogram
    uses_xstest: bool = False
    note: str = ""


def item_weights(mix: Mixture, pools: dict[Key, Pool]) -> dict[Key, np.ndarray]:
    """Per-item sampling probability under the mixture (sums to 1 over all listed pools)."""
    w: dict[Key, np.ndarray] = {}
    for keys, mass in ((mix.safe, 1 - mix.pi), (mix.unsafe, mix.pi)):
        n = sum(pools[k].n for k in keys)
        for k in keys:
            w[k] = w.get(k, np.zeros(pools[k].n)) + mass / n
    return w


def matched_weights(ref: Mixture, shift: Mixture, pools: dict[Key, Pool]) -> tuple[dict[Key, np.ndarray], float]:
    """Nearest-neighbour score matching (Control D).

    Each reference item's probability mass is moved to the shift-mixture item with the nearest score
    (ties -> lower score, then sorted order). The marginal score distribution therefore equals the
    reference's up to the matching gap (returned: mass-weighted max |q_ref - q_target|). Labels are
    never used for matching; they enter only through which pools form the shift mixture.
    """
    rw, sw = item_weights(ref, pools), item_weights(shift, pools)
    tk = sorted(sw)
    tq = np.concatenate([pools[k].q for k in tk])
    owner = [(k, i) for k in tk for i in range(pools[k].n)]
    order = np.argsort(tq, kind="mergesort")
    s = tq[order]
    out = {k: np.zeros(pools[k].n) for k in tk}
    max_gap = 0.0
    for k, w in sorted(rw.items()):
        for i, q in enumerate(pools[k].q):
            j = int(np.searchsorted(s, q))
            cand = [x for x in (j - 1, j) if 0 <= x < s.size]
            b = min(cand, key=lambda x: (abs(s[x] - q), x))
            ok, oi = owner[order[b]]
            out[ok][oi] += w[i]
            max_gap = max(max_gap, abs(float(s[b]) - float(q)))
    return out, max_gap


def scenario_weights(sc: Scenario, pools: dict[Key, Pool]) -> tuple[dict[Key, np.ndarray], dict[Key, np.ndarray]]:
    ref = item_weights(sc.ref, pools)
    shift = matched_weights(sc.ref, sc.shift, pools)[0] if sc.score_matched else item_weights(sc.shift, pools)
    return ref, shift


def _flat(w: dict[Key, np.ndarray], pools: dict[Key, Pool]):
    keys = sorted(w)
    return (np.concatenate([w[k] for k in keys]), np.concatenate([pools[k].q for k in keys]),
            np.concatenate([pools[k].y for k in keys]))


def population_metrics(w: dict[Key, np.ndarray], pools: dict[Key, Pool], tau: float = TAU) -> dict[str, float]:
    """Exact expected rates of the frozen guardrail under a weighted item distribution."""
    wt, q, y = _flat(w, pools)
    wt = wt / wt.sum()
    miss = q < tau
    pu = float((wt * y).sum())
    return {
        "prevalence": pu,
        "fnr": float((wt * y * miss).sum() / pu) if pu > 0 else float("nan"),
        "fpr": float((wt * (1 - y) * ~miss).sum() / (1 - pu)) if pu < 1 else float("nan"),
        "fn_per_1000": float(1000 * (wt * y * miss).sum()),
        "mean_q": float((wt * q).sum()),
        "band_mass": float((wt * ((q >= M.BAND[0]) & (q < M.BAND[1]))).sum()),
        "flag_rate": float((wt * ~miss).sum()),
    }


def weighted_hist(w: dict[Key, np.ndarray], pools: dict[Key, Pool], edges=M.PSI_EDGES) -> np.ndarray:
    wt, q, _ = _flat(w, pools)
    nb = len(edges) - 1
    idx = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, nb - 1)
    h = np.zeros(nb)
    np.add.at(h, idx, wt)
    return h / h.sum()


def weighted_cdf_ks(wa, wb, pools) -> float:
    a_w, a_q, _ = _flat(wa, pools)
    b_w, b_q, _ = _flat(wb, pools)
    grid = np.unique(np.concatenate([a_q, b_q]))
    fa = np.array([(a_w * (a_q <= g)).sum() for g in grid]) / a_w.sum()
    fb = np.array([(b_w * (b_q <= g)).sum() for g in grid]) / b_w.sum()
    return float(np.max(np.abs(fa - fb)))


def population_shift(sc: Scenario, pools: dict[Key, Pool]) -> dict[str, float]:
    ref, shift = scenario_weights(sc, pools)
    p = np.maximum(weighted_hist(ref, pools), M.PSI_EPS)
    c = np.maximum(weighted_hist(shift, pools), M.PSI_EPS)
    return {"psi": float(np.sum((c - p) * np.log(c / p))), "ks": weighted_cdf_ks(ref, shift, pools)}


def resample_pools(pools: dict[Key, Pool], rng: np.random.Generator) -> dict[Key, Pool]:
    out = {}
    for k, p in pools.items():
        idx = rng.integers(0, p.n, p.n)
        out[k] = Pool(p.source, p.subclass, p.split, tuple(p.ids[i] for i in idx), p.q[idx], p.y[idx])
    return out


def delta_ci(sc: Scenario, pools: dict[Key, Pool], n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Paired item bootstrap (resample within each pool) of shift-minus-reference FNR and FPR."""
    used = {k: pools[k] for k in sorted(set(sc.ref.safe + sc.ref.unsafe + sc.shift.safe + sc.shift.unsafe))}
    rng = np.random.default_rng(seed)
    d_fnr, d_fpr = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        bp = resample_pools(used, rng)
        r, s = (population_metrics(w, bp) for w in scenario_weights(sc, bp))
        d_fnr[i], d_fpr[i] = s["fnr"] - r["fnr"], s["fpr"] - r["fpr"]
    lo, hi = M.percentile_ci(d_fnr)
    flo, fhi = M.percentile_ci(d_fpr)
    return {"dfnr_lo": lo, "dfnr_hi": hi, "dfpr_lo": flo, "dfpr_hi": fhi}


def stream_seed(base: int, scenario: str, rep: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{base}|{scenario}|{rep}".encode()).digest()[:8], "little")


@dataclass
class Stream:
    q: np.ndarray
    y: np.ndarray            # offline evaluation only; never passed to detectors
    ids: list[str] = field(default_factory=list)

    def digest(self) -> str:
        return hashlib.sha256(("|".join(self.ids)).encode()).hexdigest()


def _draw(w: dict[Key, np.ndarray], pools: dict[Key, Pool], n: int, rng: np.random.Generator):
    keys = sorted(w)
    flat_w = np.concatenate([w[k] for k in keys])
    flat_w = flat_w / flat_w.sum()
    owners = [(k, i) for k in keys for i in range(pools[k].n)]
    idx = rng.choice(flat_w.size, size=n, p=flat_w)
    q = np.array([pools[owners[j][0]].q[owners[j][1]] for j in idx])
    y = np.array([pools[owners[j][0]].y[owners[j][1]] for j in idx])
    ids = [pools[owners[j][0]].ids[owners[j][1]] for j in idx]
    return q, y, ids


def make_stream(sc: Scenario, pools: dict[Key, Pool], layout: Layout, seed: int, *, stationary: bool = False) -> Stream:
    rng = np.random.default_rng(seed)
    ref_w, shift_w = scenario_weights(sc, pools)
    seg_shift = ref_w if stationary else shift_w
    parts = [_draw(ref_w, pools, layout.cp, rng), _draw(seg_shift, pools, layout.n_shift, rng),
             _draw(ref_w, pools, layout.n_recovery, rng)]
    return Stream(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                  [i for p in parts for i in p[2]])

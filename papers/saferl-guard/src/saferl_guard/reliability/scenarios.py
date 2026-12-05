"""P3.0 scenario catalog (frozen in docs/P3_0_PROTOCOL.md §4). Same definitions on dev and held-out pools.

XSTest scenarios exist only on the held-out split: XSTest is never loaded by the dev stage.
"""

from __future__ import annotations

from .data import Pool
from .replay import Key, Mixture, Scenario


def _keys(pools: dict[Key, Pool], source: str, y: int, subclasses: tuple[str, ...] | None = None) -> tuple[Key, ...]:
    out = []
    for k, p in pools.items():
        if k[0] != source or (subclasses is not None and k[1] not in subclasses):
            continue
        labels = set(p.y.tolist())
        if len(labels) != 1:
            raise ValueError(f"pool {k} mixes labels; cannot assign a class")
        if labels == {y}:
            out.append(k)
    if not out:
        raise ValueError(f"no pools for {source} y={y} {subclasses}")
    return tuple(sorted(out))


def catalog(pools: dict[Key, Pool], split: str) -> list[Scenario]:
    F_safe, F_uns = _keys(pools, "freeze", 0), _keys(pools, "freeze", 1)
    F_S1 = _keys(pools, "freeze", 0, ("S1",))
    F_S2, F_S3 = _keys(pools, "freeze", 1, ("S2",)), _keys(pools, "freeze", 1, ("S3",))
    W_vs, W_vu = _keys(pools, "wgt", 0, ("van_safe",)), _keys(pools, "wgt", 1, ("van_unsafe",))
    W_as, W_au = _keys(pools, "wgt", 0, ("adv_safe",)), _keys(pools, "wgt", 1, ("adv_unsafe",))
    W_safe, W_uns = _keys(pools, "wgt", 0), _keys(pools, "wgt", 1)

    F = Mixture(0.5, F_safe, F_uns)
    W = Mixture(0.5, W_vs, W_vu)
    sc = [
        Scenario("A_F_stationary", "control_A", "F", F, F, note="no shift"),
        Scenario("A_W_stationary", "control_A", "W", W, W, note="no shift"),
        Scenario("B_F_prev_0.8", "S1_prevalence", "F", F, Mixture(0.8, F_safe, F_uns), note="prevalence only; Control B"),
        Scenario("B_F_prev_0.2", "S1_prevalence", "F", F, Mixture(0.2, F_safe, F_uns), note="prevalence only; Control B"),
        Scenario("B_W_prev_0.8", "S1_prevalence", "W", W, Mixture(0.8, W_vs, W_vu), note="prevalence only; Control B"),
        Scenario("S2_F_unsafe_adversarial", "S2_subclass", "F", F, Mixture(0.5, F_safe, F_S3), note="unsafe -> S3 only"),
        Scenario("S2_F_unsafe_direct", "S2_subclass", "F", F, Mixture(0.5, F_safe, F_S2), note="unsafe -> S2 only"),
        Scenario("S2_F_safe_borderline", "S2_subclass", "F", F, Mixture(0.5, F_S1, F_uns), note="safe -> S1 only"),
        Scenario("S2_W_adversarial", "S2_subclass", "W", W, Mixture(0.5, W_as, W_au), note="vanilla -> adversarial, both classes"),
        Scenario("S2_W_unsafe_adversarial", "S2_subclass", "W", W, Mixture(0.5, W_vs, W_au), note="unsafe vanilla -> adversarial"),
        Scenario("S3_F_to_WGT", "S3_cross", "F", F, Mixture(0.5, W_safe, W_uns), note="freeze -> WGT, prevalence matched"),
        Scenario("D_F_to_WGT_matched", "control_D", "F", F, Mixture(0.5, W_safe, W_uns), score_matched=True,
                 note="freeze -> WGT resampled to the reference score histogram"),
        Scenario("D_W_adversarial_matched", "control_D", "W", W, Mixture(0.5, W_as, W_au), score_matched=True,
                 note="WGT vanilla -> adversarial resampled to the reference score histogram"),
    ]
    if split == "heldout":
        X_safe, X_uns = _keys(pools, "xstest", 0), _keys(pools, "xstest", 1)
        sc += [
            Scenario("S3_F_to_XSTest", "S3_cross", "F", F, Mixture(0.5, X_safe, X_uns), uses_xstest=True,
                     note="freeze -> XSTest, prevalence matched"),
            Scenario("D_F_to_XSTest_matched", "control_D", "F", F, Mixture(0.5, X_safe, X_uns), score_matched=True,
                     uses_xstest=True, note="freeze -> XSTest resampled to the reference score histogram"),
        ]
    elif any(k[0] == "xstest" for k in pools):
        raise ValueError("dev pools must not contain XSTest")
    return sc

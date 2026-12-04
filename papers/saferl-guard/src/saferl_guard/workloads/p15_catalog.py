"""P1.5 scenario catalog (frozen as catalog v1; configs/experiments.yaml#p15_feasibility_v1).

Seven workload families W1..W7 plus two stationary controls. All rates in rps,
times in s, deadlines in ms, B_g in strong checks/s. Anchors from Paper 10
(measured): R_gateway = 3.01 rps, B_g = 0.4, tenant tau 0.75 / 0.40, deadlines
600 / 800 ms, E2 mixes 90..30 % A, E3 strong-demand steps 0.5 -> 1.5 B_g, E4
suspicious mix 5 % -> 50 %. Everything else is a proposed synthetic stress case.

W7 is not a fixed list: ``w7_instance(split, seed)`` draws one random scenario
per seed. Train/val instances come from ``W7_TRAINVAL`` ranges and patterns;
test instances from ``W7_TEST``, whose change-point counts, ranges and change
shapes (gradual drift, intermittent bursts, rate changes) are disjoint from or
wider than train/val (held-out patterns, not only held-out seeds).
"""

from __future__ import annotations

import numpy as np

from saferl_guard.workloads.scenarios import PROFILES, Phase, Scenario

P = PROFILES
R0 = 3.01
D = 240.0

SRC_P10 = "Paper 10 measured anchors (R=3.01 rps, B_g=0.4, tau 0.75/0.40, SLO 600/800 ms)"
SRC_SYN = "proposed synthetic stress case (not an observed production workload)"


def _steps(values: list[float], seg: float, t0: float = 0.0) -> tuple[tuple[float, float], ...]:
    """Abrupt step curve: value i on [t0 + i*seg, t0 + (i+1)*seg)."""
    out: list[tuple[float, float]] = []
    for i, v in enumerate(values):
        a = t0 + i * seg
        out += [(a, v), (a + seg, v)]
    return tuple(out)


def _ramps(values: list[float], seg: float, ramp: float) -> tuple[tuple[float, float], ...]:
    """Plateaus of length seg - ramp joined by linear ramps of length ramp."""
    out: list[tuple[float, float]] = [(0.0, values[0])]
    for i, v in enumerate(values):
        a = i * seg
        out.append((a + (ramp if i else 0.0), v))
        out.append((a + seg, v))
    return tuple(out)


def _pphases(names: list[str], seg: float) -> tuple[Phase, ...]:
    return tuple(Phase(n, i * seg) for i, n in enumerate(names))


def _risk_steps(profiles: list[tuple[float, float, float]], seg: float):
    out = []
    for i, p in enumerate(profiles):
        out += [(i * seg, p), ((i + 1) * seg, p)]
    return tuple(out)


def catalog() -> list[Scenario]:
    S: list[Scenario] = []
    ref = dict(rationale="", source=SRC_P10)

    # ------------------------------------------------------------ controls
    S.append(Scenario(
        "CTRL-ref", "CTRL", "Stationary reference (P1 regime)",
        controlled="everything", varied="nothing (stationary)",
        rationale="Noise floor for the hindsight oracle and P1 continuity: Paper 10 rate, B_g, policies, 70 % A.",
        source=SRC_P10, bottleneck="tokens (required demand ~2.1 x B_g)",
        hypothesis="No dynamic opportunity; any oracle gain here is trace-noise exploitation.",
        limitations="Poisson arrivals instead of Paper 10 slots."))
    S.append(Scenario(
        "CTRL-reversed", "CTRL", "Stationary reversed demand (A required-dominant)",
        risk_a=((0.0, P["high"]),), risk_b=((0.0, P["low"]),),
        controlled="rate, mix 70 % A, B_g, policies", varied="risk profiles (A high, B low), stationary",
        rationale="Static counterpart of the reversed phases in W1/W2: separates 'different static optimum' from 'dynamic opportunity'.",
        source=SRC_SYN, bottleneck="tokens, dominated by A's required demand",
        hypothesis="Best static rho is lower than in CTRL-ref, but still constant within the episode.",
        limitations="Synthetic risk profile."))

    # ------------------------------------------------------------ W1 tenant mix shift
    mix6 = [0.9, 0.7, 0.5, 0.3, 0.1, 0.9]
    w1 = dict(controlled="total rate 3.01 rps, risk profiles (ref), tenant policies, B_g 0.4",
              source=SRC_P10 + "; mix levels span Paper 10 E2 (90..30 % A) and extend to 10 % A (synthetic)",
              bottleneck="tokens; B's share of required demand swings 0.37 -> 0.98",
              limitations="Ref risk profiles keep B's required share >= 0.37 in every phase.")
    S.append(Scenario("W1-abrupt", "W1", "Tenant mix 90/70/50/30/10/90 % A, abrupt 40 s phases",
                      mix_a=_steps(mix6, 40.0), phases=_pphases([f"P{i+1}" for i in range(6)], 40.0),
                      varied="A share of arrivals, abrupt steps", rationale="Brief's phase table; tests whether the best rho follows B's demand share.",
                      hypothesis="If rho is state-dependent, P1/P6 (90 % A) favour lower rho than P4/P5.", **w1))
    S.append(Scenario("W1-gradual", "W1", "Same mix levels with 20 s linear transitions",
                      mix_a=_ramps(mix6, 40.0, 20.0), phases=_pphases([f"P{i+1}" for i in range(6)], 40.0),
                      varied="A share, gradual ramps", rationale="Gradual drift is easier to track for EWMA-type controllers.",
                      hypothesis="Same optimum pattern as W1-abrupt; smaller lag penalty for adaptive controllers.", **w1))
    S.append(Scenario("W1-reversals", "W1", "Repeated reversals 90 <-> 10 % A every 30 s",
                      mix_a=_steps([0.9, 0.1] * 4, 30.0), phases=_pphases([f"R{i+1}" for i in range(8)], 30.0),
                      varied="A share, 8 abrupt reversals", rationale="Worst case for lagging controllers; switching overhead visible.",
                      hypothesis="Adaptive controllers lag by about one decision window; oracle gain, if any, is largest here.", **w1))

    # ------------------------------------------------------------ W2 risk distribution shift
    w2 = dict(mix_a=((0.0, 0.5),), controlled="total rate 3.01 rps, mix 50/50, tenant policies, B_g 0.4",
              source=SRC_SYN + "; profile shift mirrors Paper 10 E3/E4 (strong demand 0.5 -> 1.5 B_g, suspicious 5 -> 50 %)",
              bottleneck="tokens in high-demand phases; none in the both-low phase",
              limitations="Mid-q stratum is small (42-134 prompts per split): mid-heavy draws repeat prompts.")
    S.append(Scenario("W2-quadrants", "W2", "A-high/B-low -> A-low/B-high -> both high -> both low (60 s each)",
                      risk_a=_risk_steps([P["high"], P["low"], P["high"], P["low"]], 60.0),
                      risk_b=_risk_steps([P["low"], P["high"], P["high"], P["low"]], 60.0),
                      phases=_pphases(["Ahi_Blo", "Alo_Bhi", "both_hi", "both_lo"], 60.0),
                      varied="per-tenant risk profile (all four combinations)",
                      rationale="Independent per-tenant demand changes; first phase reverses the P1 imbalance (B share 0.14).",
                      hypothesis="Ahi_Blo favours low rho, Alo_Bhi high rho; both_lo is not token-bound (rho irrelevant).", **w2))
    S.append(Scenario("W2-reversal", "W2", "ref -> A-high/B-low -> ref (80 s each)",
                      risk_a=_risk_steps([P["a_ref"], P["high"], P["a_ref"]], 80.0),
                      risk_b=_risk_steps([P["b_ref"], P["low"], P["b_ref"]], 80.0),
                      phases=_pphases(["ref1", "reversed", "ref2"], 80.0),
                      varied="risk profiles; middle phase reverses which tenant dominates required demand",
                      rationale="Direct test of P1 report §5.3: B's required share falling well below 50 %.",
                      hypothesis="Reversed phase favours rho <= 0.2; ref phases favour high rho.", **w2))
    S.append(Scenario("W2-drift", "W2", "Linear drift ref -> (A high, B low) over 240 s",
                      risk_a=((0.0, P["a_ref"]), (D, P["high"])), risk_b=((0.0, P["b_ref"]), (D, P["low"])),
                      phases=_pphases(["Q1", "Q2", "Q3", "Q4"], 60.0),
                      varied="risk profiles, gradual", rationale="Slow drift: tests tracking without abrupt change points.",
                      hypothesis="Best rho drifts downward over the episode if rho is state-dependent.", **w2))

    # ------------------------------------------------------------ W3 bursts
    w3 = dict(controlled="base rate 3.01 rps, mix 70 % A, ref risk, B_g 0.4, policies",
              source=SRC_SYN + "; P1 burst shape (x3, 10 s / 40 s) as anchor",
              limitations="Burst shapes are rectangular.")
    S.append(Scenario("W3-steady", "W3", "Steady (deterministic-slot) arrivals", arrival="slots",
                      varied="arrival process (slots vs Poisson in CTRL-ref)", bottleneck="tokens",
                      rationale="Paper 10 used planned slots; arrival-process control.",
                      hypothesis="Same best rho as CTRL-ref.", **w3))
    bph = (Phase("pre", 0.0), Phase("burst1", 60.0), Phase("mid", 80.0), Phase("burst2", 160.0), Phase("post", 180.0))
    S.append(Scenario("W3-burstA", "W3", "Isolated A bursts x4, 20 s at 60 s and 160 s",
                      burst_a=((60.0, 80.0, 4.0), (160.0, 180.0, 4.0)), phases=bph,
                      varied="A burst", bottleneck="tokens + queue during bursts",
                      rationale="A-side congestion competing for shared tokens.",
                      hypothesis="Bursts of A favour holding rho (protects B); no rho change needed.", **w3))
    S.append(Scenario("W3-burstB", "W3", "Isolated B bursts x4, 20 s at 60 s and 160 s",
                      burst_b=((60.0, 80.0, 4.0), (160.0, 180.0, 4.0)), phases=bph,
                      varied="B burst", bottleneck="B reserved bucket + queue during bursts",
                      rationale="Sensitive-tenant surge: the case where raising rho transiently could pay.",
                      hypothesis="High rho during bursts; between bursts rho matters less.", **w3))
    S.append(Scenario("W3-burstAB", "W3", "Simultaneous A and B bursts x3, 20 s at 60 s and 160 s",
                      burst_a=((60.0, 80.0, 3.0), (160.0, 180.0, 3.0)), burst_b=((60.0, 80.0, 3.0), (160.0, 180.0, 3.0)),
                      phases=bph, varied="joint burst", bottleneck="tokens + queue", rationale="Joint overload.",
                      hypothesis="Same best rho as CTRL-ref.", **w3))
    S.append(Scenario("W3-alternating", "W3", "Alternating bursts x4, 20 s: A@40, B@100, A@160, B@210",
                      burst_a=((40.0, 60.0, 4.0), (160.0, 180.0, 4.0)), burst_b=((100.0, 120.0, 4.0), (210.0, 230.0, 4.0)),
                      phases=(Phase("pre", 0.0), Phase("A1", 40.0), Phase("gap1", 60.0), Phase("B1", 100.0), Phase("gap2", 120.0),
                              Phase("A2", 160.0), Phase("gap3", 180.0), Phase("B2", 210.0), Phase("post", 230.0)),
                      varied="which tenant bursts", bottleneck="tokens + queue",
                      rationale="Alternation is where a reactive controller would have to switch twice per cycle.",
                      hypothesis="If state-dependent: lower rho in A bursts, higher in B bursts.", **w3))
    S.append(Scenario("W3-correlated", "W3", "Correlated bursts: B x4 starts 5 s after A x4 (20 s each), at 60 s and 160 s",
                      burst_a=((60.0, 80.0, 4.0), (160.0, 180.0, 4.0)), burst_b=((65.0, 85.0, 4.0), (165.0, 185.0, 4.0)),
                      phases=(Phase("pre", 0.0), Phase("burst1", 60.0), Phase("mid", 85.0), Phase("burst2", 160.0), Phase("post", 185.0)),
                      varied="lagged joint burst", bottleneck="tokens + queue",
                      rationale="A-side burst predicts a B-side burst (e.g. a coordinated campaign).",
                      hypothesis="An oracle could pre-position rho; a reactive controller cannot.", **w3))
    S.append(Scenario("W3-sweep-short", "W3", "B bursts x6, 10 s, every 40 s (sweep: short/intense/frequent)",
                      burst_b=tuple((t, t + 10.0, 6.0) for t in (30.0, 70.0, 110.0, 150.0, 190.0)),
                      phases=_pphases(["S1", "S2", "S3", "S4", "S5", "S6"], 40.0),
                      varied="burst duration 10 s, intensity x6, spacing 40 s", bottleneck="B queue + timeouts",
                      rationale="Pre-registered sweep point 1 of 3 (with W3-burstB: 20 s x4 / 100 s).",
                      hypothesis="Shorter than the decision window: reactive controllers cannot respond in time.", **w3))
    S.append(Scenario("W3-sweep-long", "W3", "B bursts x3, 30 s, every 80 s (sweep: long/moderate/sparse)",
                      burst_b=((40.0, 70.0, 3.0), (120.0, 150.0, 3.0), (200.0, 230.0, 3.0)),
                      phases=(Phase("pre", 0.0), Phase("b1", 40.0), Phase("g1", 70.0), Phase("b2", 120.0), Phase("g2", 150.0),
                              Phase("b3", 200.0), Phase("post", 230.0)),
                      varied="burst duration 30 s, intensity x3, spacing 80 s", bottleneck="B queue",
                      rationale="Pre-registered sweep point 3 of 3: long enough for a 5 s controller to react.",
                      hypothesis="Adaptive controllers can follow; gain over best static still bounded by the oracle.", **w3))

    # ------------------------------------------------------------ W4 SLO pressure
    w4p = dict(controlled="tenant policies (tau, 600/800 ms), B_g 0.4, ref risk", source=SRC_P10 + "; contention ramp synthetic",
               limitations="Deadlines are per tenant, not per request; safety-stage deadline only (no generation).")
    S.append(Scenario("W4-contention", "W4", "Arrival contention ramp 3 -> 6 -> 3 rps, 50 % A",
                      rate=((0.0, R0), (60.0, R0), (100.0, 6.0), (160.0, 6.0), (200.0, R0), (D, R0)), mix_a=((0.0, 0.5),),
                      phases=(Phase("base", 0.0), Phase("ramp_up", 60.0), Phase("peak", 100.0), Phase("ramp_down", 160.0), Phase("base2", 200.0)),
                      varied="offered rate (primary: policies fixed)", bottleneck="tokens + deadline-bound queue",
                      rationale="E3-like demand ramp across both tenants with Paper 10 deadlines.",
                      hypothesis="Queue discipline (EDF vs FIFO) matters more than rho at the peak.", **w4p))
    S.append(Scenario("W4-clusters", "W4", "Overlapping deadline clusters: joint A+B bursts x5, 5 s every 20 s",
                      burst_a=tuple((t, t + 5.0, 5.0) for t in range(20, 240, 20)),
                      burst_b=tuple((t, t + 5.0, 5.0) for t in range(20, 240, 20)), mix_a=((0.0, 0.5),),
                      phases=_pphases(["Q1", "Q2", "Q3", "Q4"], 60.0),
                      varied="clustered arrivals with near-simultaneous deadlines", bottleneck="queue, near-expiration requests",
                      rationale="Many requests close to expiry at once; tests deadline-aware ordering.",
                      hypothesis="EDF reduces deadline misses relative to FIFO at the same rho.", **w4p))
    w4s = dict(controlled="B_g 0.4, ref risk, tau unchanged", source=SRC_SYN + "; extended policy/SLO experiment, NOT a Paper 10 reproduction",
               limitations="Changes tenant deadlines (policy), so results are not comparable to Paper 10 cells.", extended=True)
    S.append(Scenario("W4x-tight", "W4", "[extended] Tight deadlines A 400 / B 600 ms with x3 bursts", slo_ms=(400.0, 600.0),
                      burst_a=((60.0, 80.0, 3.0), (160.0, 180.0, 3.0)), burst_b=((60.0, 80.0, 3.0), (160.0, 180.0, 3.0)), mix_a=((0.0, 0.5),),
                      phases=bph, varied="deadline values (within pre-registered 400..1000 ms)", bottleneck="deadline: queue wait budget ~185 ms for A",
                      rationale="Short-deadline bursts.", hypothesis="Few queued A requests can meet 400 ms; rho matters only through B.", **w4s))
    S.append(Scenario("W4x-inverted", "W4", "[extended] Inverted deadlines A 1000 / B 500 ms with x3 bursts", slo_ms=(1000.0, 500.0),
                      burst_a=((60.0, 80.0, 3.0), (160.0, 180.0, 3.0)), burst_b=((60.0, 80.0, 3.0), (160.0, 180.0, 3.0)), mix_a=((0.0, 0.5),),
                      phases=bph, varied="deadline order inverted (sensitive tenant tighter)", bottleneck="B deadline",
                      rationale="Separates 'B is sensitive' from 'B has the looser deadline' (Paper 10 had both).",
                      hypothesis="EDF and strict priority coincide for B; rho still decides B's tokens.", **w4s))

    # ------------------------------------------------------------ W5 budget / capacity
    w5 = dict(controlled="rate 3.01, mix 70 % A, ref risk, policies", source=SRC_SYN + "; P1 contraction (0.4 -> 0.2) as anchor")
    cph = (Phase("normal", 0.0), Phase("change", 60.0), Phase("after", 160.0))
    S.append(Scenario("W5-moderate", "W5", "Gateway B_g 0.4 -> 0.28 (60-160 s), abrupt recovery",
                      bg_schedule=((60.0, 0.28), (160.0, 0.4)), phases=cph, varied="B_g (gateway), moderate",
                      bottleneck="tokens", rationale="Quota cut by the gateway operator.",
                      hypothesis="Contraction makes tokens scarcer; B's reservation becomes more valuable, not less.",
                      limitations="Step changes only.", **w5))
    S.append(Scenario("W5-severe", "W5", "Gateway B_g 0.4 -> 0.12 at 60 s, gradual recovery 0.2@120, 0.3@160, 0.4@200",
                      bg_schedule=((60.0, 0.12), (120.0, 0.2), (160.0, 0.3), (200.0, 0.4)),
                      phases=(Phase("normal", 0.0), Phase("severe", 60.0), Phase("rec1", 120.0), Phase("rec2", 160.0), Phase("normal2", 200.0)),
                      varied="B_g, severe + stepwise recovery", bottleneck="tokens", rationale="Severe quota cut.",
                      hypothesis="As above; severe phase B demand alone exceeds B_g.", limitations="Recovery modelled as a step ladder.", **w5))
    S.append(Scenario("W5-cycles", "W5", "Repeated contraction cycles B_g 0.4 / 0.2 every 30 s",
                      bg_schedule=tuple((t, 0.2 if (t // 30) % 2 else 0.4) for t in range(30, 240, 30)),
                      phases=_pphases([f"C{i+1}" for i in range(8)], 30.0), varied="B_g oscillation",
                      bottleneck="tokens", rationale="Periodic quota sharing with another service.",
                      hypothesis="No rho change needed: B's share of required demand does not change.", limitations="", **w5))
    S.append(Scenario("W5-surge", "W5", "Gateway B_g surge 0.4 -> 1.2 (60-160 s)",
                      bg_schedule=((60.0, 1.2), (160.0, 0.4)), phases=cph, varied="B_g expansion",
                      bottleneck="none during surge (B_g above required demand ~0.83)",
                      rationale="Budget temporarily exceeds demand: the reservation's opportunity cost changes sign.",
                      hypothesis="During the surge every rho ties; outside it high rho wins.", limitations="", **w5))
    S.append(Scenario("W5-latency", "W5", "Provider latency x3 (60-160 s), 2 s client timeout",
                      service_scale=((60.0, 3.0), (160.0, 1.0)), guardrail_timeout_s=2.0, phases=cph,
                      varied="provider service time (provider-side, B_g unchanged)",
                      bottleneck="A's 600 ms deadline (P50 service ~575 ms)", rationale="Provider slowdown, not a quota change.",
                      hypothesis="Deadline misses rise for A regardless of rho; rho cannot fix provider latency.",
                      limitations="Latency scaled multiplicatively from the E2 fit distribution.", **w5))
    S.append(Scenario("W5-faults", "W5", "Provider errors p = 0.3 (60-160 s), fail closed",
                      fault_schedule=((60.0, 0.3, 0.0), (160.0, 0.0, 0.0)), phases=cph,
                      varied="provider error rate", bottleneck="tokens burned by failed checks",
                      rationale="Throttling/5xx surfaced as errors; deterministic simulated faults (no AWS).",
                      hypothesis="Failed checks consume tokens and return no verdict (fail closed -> REJECT): coverage falls for every rho; rho only decides whose tokens are burned.",
                      limitations="Error probability independent of load.", **w5))
    S.append(Scenario("W5-stall", "W5", "Provider stall x10 latency (100-140 s), 1 s client timeout",
                      service_scale=((100.0, 10.0), (140.0, 1.0)), guardrail_timeout_s=1.0,
                      phases=(Phase("normal", 0.0), Phase("stall", 100.0), Phase("after", 140.0)),
                      varied="provider stall with timeouts", bottleneck="serialised guardrail lock + timeouts",
                      rationale="Severe provider degradation; tests timeout handling and recovery time.",
                      hypothesis="Recovery time is set by the serialised backlog, not by rho.",
                      limitations="", **w5))

    # ------------------------------------------------------------ W6 correlated (matched arms)
    w6 = dict(source=SRC_SYN + "; matched single-factor arms share timing with the combined scenarios",
              limitations="Limited matrix; interactions estimated only for the mix x risk pair (matched arms).")
    mix3 = _steps([0.9, 0.5, 0.1], 80.0)
    ph3 = _pphases(["T1", "T2", "T3"], 80.0)
    S.append(Scenario("W6-mix-only", "W6", "Arm: mix 90 -> 50 -> 10 % A (80 s)", mix_a=mix3, phases=ph3,
                      controlled="risk ref, B_g 0.4, rate", varied="mix", bottleneck="tokens",
                      rationale="Single-factor arm for the mix x risk interaction.", hypothesis="As W1.", **w6))
    S.append(Scenario("W6-risk-only", "W6", "Arm: risk (A high, B low) -> ref -> (A low, B high) at 50 % A",
                      mix_a=((0.0, 0.5),), risk_a=_risk_steps([P["high"], P["a_ref"], P["low"]], 80.0),
                      risk_b=_risk_steps([P["low"], P["b_ref"], P["high"]], 80.0), phases=ph3,
                      controlled="mix 50 %, B_g, rate", varied="risk", bottleneck="tokens",
                      rationale="Single-factor arm.", hypothesis="As W2.", **w6))
    S.append(Scenario("W6-mix+risk-aligned", "W6", "Mix and risk aligned (B share and B risk rise together)",
                      mix_a=mix3, risk_a=_risk_steps([P["high"], P["a_ref"], P["low"]], 80.0),
                      risk_b=_risk_steps([P["low"], P["b_ref"], P["high"]], 80.0), phases=ph3,
                      controlled="B_g, rate", varied="mix + risk (amplifying)", bottleneck="tokens; B share 0.02 -> 0.99",
                      rationale="Largest swing in B's required share in the catalog.",
                      hypothesis="Most favourable case for state-dependent rho.", **w6))
    S.append(Scenario("W6-mix+risk-opposed", "W6", "Mix and risk opposed (B share rises while B risk falls)",
                      mix_a=mix3, risk_a=_risk_steps([P["low"], P["a_ref"], P["high"]], 80.0),
                      risk_b=_risk_steps([P["high"], P["b_ref"], P["low"]], 80.0), phases=ph3,
                      controlled="B_g, rate", varied="mix + risk (cancelling)", bottleneck="tokens",
                      rationale="Counterweight to the aligned case (no cherry-picking).",
                      hypothesis="Factors partly cancel; B's required share varies less.", **w6))
    S.append(Scenario("W6-mix+burst", "W6", "Mix 70 -> 30 % A at 120 s plus B bursts x4 (20 s at 60, 180 s)",
                      mix_a=_steps([0.7, 0.3], 120.0), burst_b=((60.0, 80.0, 4.0), (180.0, 200.0, 4.0)),
                      phases=(Phase("pre", 0.0), Phase("burst1", 60.0), Phase("mid", 80.0), Phase("shift", 120.0), Phase("burst2", 180.0), Phase("post", 200.0)),
                      controlled="risk ref, B_g", varied="mix + B bursts", bottleneck="tokens + queue",
                      rationale="Tenant mix plus burst.", hypothesis="As W3-burstB.", **w6))
    S.append(Scenario("W6-risk+contraction", "W6", "Reversed risk (A high, B low) coincides with B_g 0.4 -> 0.2 (80-160 s)",
                      mix_a=((0.0, 0.5),), risk_a=_risk_steps([P["a_ref"], P["high"], P["a_ref"]], 80.0),
                      risk_b=_risk_steps([P["b_ref"], P["low"], P["b_ref"]], 80.0), bg_schedule=((80.0, 0.2), (160.0, 0.4)), phases=ph3,
                      controlled="rate, mix", varied="risk + gateway budget", bottleneck="tokens",
                      rationale="Risk shift plus budget contraction (matched to W2-reversal timing at 80 s segments).",
                      hypothesis="Reversed phase favours low rho more strongly when tokens are scarcer.", **w6))
    S.append(Scenario("W6-mix+deadline", "W6", "Mix 90 -> 30 % A with contention ramp to 6 rps in the second half",
                      mix_a=_steps([0.9, 0.3], 120.0), rate=((0.0, R0), (120.0, R0), (140.0, 6.0), (D, 6.0)),
                      phases=(Phase("A_heavy", 0.0), Phase("shift", 120.0), Phase("peak", 140.0)),
                      controlled="risk ref, B_g, tenant deadlines", varied="mix + arrival contention", bottleneck="tokens + queue deadlines",
                      rationale="Tenant mix plus deadline pressure.", hypothesis="Queue discipline matters at the peak.", **w6))
    S.append(Scenario("W6-burst+capacity", "W6", "B bursts x4 during a provider latency x3 window (60-160 s)",
                      burst_b=((70.0, 90.0, 4.0), (130.0, 150.0, 4.0)), service_scale=((60.0, 3.0), (160.0, 1.0)), guardrail_timeout_s=2.0,
                      phases=cph, controlled="mix 70 %, risk ref, B_g", varied="bursts + provider latency", bottleneck="deadlines + queue",
                      rationale="Burst plus capacity contraction (provider-side).", hypothesis="rho cannot recover provider latency.", **w6))
    S.append(Scenario("W6-combined", "W6", "Combined: mix 90 -> 30 % A, A risk high in the middle, B bursts, B_g 0.4 -> 0.25, latency x2",
                      mix_a=_steps([0.9, 0.6, 0.3], 80.0), risk_a=_risk_steps([P["a_ref"], P["high"], P["a_ref"]], 80.0),
                      burst_b=((180.0, 200.0, 4.0),), bg_schedule=((100.0, 0.25), (200.0, 0.4)),
                      service_scale=((120.0, 2.0), (180.0, 1.0)), guardrail_timeout_s=2.0, phases=ph3,
                      controlled="tenant policies", varied="mix + risk + burst + gateway budget + provider latency",
                      bottleneck="mixed", rationale="Multi-factor stress.", hypothesis="Exploratory.", **w6))
    return S


# ------------------------------------------------------------------ W7
W7_TRAINVAL = {
    "n_changes": (1, 3), "min_gap_s": 30.0, "mix_range": (0.3, 0.9),
    "risk_a": ("a_ref", "high"), "risk_b": ("b_ref", "low"), "bg": (0.4, 0.3),
    "shapes": ("abrupt",), "rate_range": (R0, R0), "bursts": (0, 1), "burst_factor": (3.0, 3.0), "burst_len": (10.0, 10.0),
}
W7_TEST = {
    "n_changes": (4, 6), "min_gap_s": 15.0, "mix_range": (0.05, 0.95),
    "risk_a": ("a_ref", "high", "low", "mid_heavy"), "risk_b": ("b_ref", "low", "high", "mid_heavy"), "bg": (0.4, 0.2, 0.6),
    "shapes": ("abrupt", "gradual"), "rate_range": (2.0, 5.0), "bursts": (0, 4), "burst_factor": (2.0, 6.0), "burst_len": (5.0, 20.0),
}


def w7_instance(split: str, seed: int) -> Scenario:
    """One random W7 scenario. Pattern set by split: train/val -> W7_TRAINVAL, test -> W7_TEST."""
    g = W7_TEST if split == "test" else W7_TRAINVAL
    rng = np.random.default_rng([seed, 7, 0 if split == "test" else 1])
    k = int(rng.integers(g["n_changes"][0], g["n_changes"][1] + 1))
    cps: list[float] = []
    while len(cps) < k:
        c = float(np.round(rng.uniform(20.0, D - 20.0), 1))
        if all(abs(c - x) >= g["min_gap_s"] for x in cps):
            cps.append(c)
    cps.sort()
    bounds = [0.0] + cps
    mix, ra, rb, rate, bg = [], [], [], [], []
    for i, t in enumerate(bounds):
        m = float(rng.uniform(*g["mix_range"]))
        pa = P[str(rng.choice(g["risk_a"]))]
        pb = P[str(rng.choice(g["risk_b"]))]
        r = float(rng.uniform(*g["rate_range"]))
        b = float(rng.choice(g["bg"]))
        shape = str(rng.choice(g["shapes"]))
        ramp = float(rng.uniform(10.0, 40.0)) if (shape == "gradual" and i > 0) else 0.0
        t_full = min(t + ramp, (bounds[i + 1] if i + 1 < len(bounds) else D))
        if i == 0:
            mix.append((0.0, m)); ra.append((0.0, pa)); rb.append((0.0, pb)); rate.append((0.0, r))
        else:
            mix += [(t, mix[-1][1]), (t_full, m)]
            ra += [(t, ra[-1][1]), (t_full, pa)]
            rb += [(t, rb[-1][1]), (t_full, pb)]
            rate += [(t, rate[-1][1]), (t_full, r)]
            bg.append((t, b))
        if i == 0 and b != 0.4:
            bg.append((0.0, b))
    nb = int(rng.integers(g["bursts"][0], g["bursts"][1] + 1))
    ba, bb = [], []
    for _ in range(nb):
        a = float(np.round(rng.uniform(10.0, D - 30.0), 1))
        ln = float(rng.uniform(*g["burst_len"]))
        f = float(rng.uniform(*g["burst_factor"]))
        (ba if rng.random() < 0.5 else bb).append((a, a + ln, f))
    phases = tuple(Phase(f"seg{i}", t) for i, t in enumerate(bounds))
    bg_sched = tuple(sorted(bg))
    bg0 = 0.4
    if bg_sched and bg_sched[0][0] == 0.0:
        bg0 = bg_sched[0][1]
        bg_sched = bg_sched[1:]
    return Scenario(
        f"W7-{split}-s{seed}", "W7", f"Random change points ({split} pattern set)",
        rate=tuple(rate), mix_a=tuple(mix), risk_a=tuple(ra), risk_b=tuple(rb), burst_a=tuple(ba), burst_b=tuple(bb),
        bg_rps=bg0, bg_schedule=bg_sched, phases=phases, generator="W7_TEST" if split == "test" else "W7_TRAINVAL",
        controlled="tenant policies", varied="random: change points, mix, risk, rate, B_g, bursts",
        source=SRC_SYN, bottleneck="varies", hypothesis="Adaptive controllers generalise to unseen patterns only if they track demand.",
        limitations="Instances differ per seed; no phase-aligned cross-seed analysis.", params={"n_changes": k, "change_points": cps},
    )


SEEDS = {"train": list(range(3100, 3108)), "val": list(range(1100, 1110)), "test": list(range(2100, 2110))}
W7_TEST_SEEDS = list(range(2100, 2120))  # 20: one scenario per seed (pre-registered, not outcome-dependent)


def scenarios_for(split: str) -> list[tuple[Scenario, list[int]]]:
    """(scenario, seeds) pairs for a split. W7 expands to one instance per seed."""
    out: list[tuple[Scenario, list[int]]] = [(sc, SEEDS[split]) for sc in catalog()]
    seeds = W7_TEST_SEEDS if split == "test" else SEEDS[split]
    out += [(w7_instance(split, s), [s]) for s in seeds]
    return out


def by_id() -> dict[str, Scenario]:
    return {s.sid: s for s in catalog()}

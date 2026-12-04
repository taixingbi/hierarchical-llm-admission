# P1.5 report: dynamic workload coverage and adaptive-scheduling feasibility (2026-12-04)

**Bottom line.** Across 7 workload families (34 scenarios in W1–W6 + 20 held-out random W7 instances) plus 2
stationary controls, the optimal reservation does **not** change over time in any exploitable way.
The validation-selected best fixed ρ is 0.8 in every scenario. It stays best on test and under every
imputation and service variant. A val-fitted clairvoyant ρ schedule never beats it (−0.012 … +0.002 J;
significantly worse in 10 of 36 scenarios). The approximate hindsight oracle's gain (+0.013 … +0.028 J)
is the same size as on stationary controls, where there is nothing to adapt to (noise floor +0.023 J).
No scenario meets the pre-registered criteria. The simulator calibration gate P1-G2 V2 also **failed**.
**PPO: NO-GO** for the current reward and action space. The constant optimum is structural: ρ = 0.8
reserves both inflight slots for Tenant B, and J gives no weight to Tenant A's coverage. Zero
scheduler-induced bypass and zero budget violations occurred in 27,240 policy episodes and 156,134
oracle evaluations.

Every number is a **simulator_estimate** unless marked **measured**. Because P1-G2 V2 failed, all P1.5
simulator findings are **exploratory** (`docs/P1_5_PROTOCOL.md` §2). Full per-scenario tables:
`results/p1_5/analysis/tables.md`. PPO was not trained.

## 1. Gates and status

| Gate / stage | Result | Evidence |
|---|---|---|
| P1-G2 V1 (preserved) | FAIL (observed 13/16, blind 9/16) | `results/p1_queue_calibration/` |
| P1-G2 V2 development check (in-sample, not a gate) | observed 16/16, blind 15/16 | `results/p1_5/calibration_v2_dev/` |
| **P1-G2 V2 held-out E3/E4 (pre-registered gate)** | **FAIL**: observed 8/8, blind 7/8 | `results/p1_5/calibration_v2_heldout/` |
| P1 reproduction after simulator changes | exact (21,718 values, 0 mismatches) | §9 |
| Tests | 165 passed (34 new, several parametrised) | `tests/` |
| Val selection frozen before test traces | yes (commit `d90f704`) | `results/p1_5/selection/` |
| PPO GO/NO-GO | **NO-GO** | §8 |

## 2. Calibration V2 (P1-G2 V2)

The model and thresholds were fixed and committed (`1f42c29`) before any V2 run on E3/E4. The E3/E4 files
were pinned by sha256 (`data/manifests/paper10_e3e4_v2.json`; unchanged since Paper 10's camera-ready
commit). V2 consists of:

- an equal-weight mixture of three development guardrail sessions for service time (P50/P95/P99
  188/290/383 ms);
- (gt, q-bin) imputation fit on development verdicts;
- leave-one-experiment-out blind mode.

Thresholds are V1's, unchanged.

| verdict mode | held-out configs passing | failing | sim bypass |
|---|---|---|---|
| observed | 8/8 | — | 0 |
| blind | 7/8 | E4 always_strong: G_safe 0.147 vs 0.133 rps measured (+10.2 %, limit 5 %) | 0 |

- **Latency.** Held-out strong P95 errors were −12.9 % … +4.5 % (V1 had +15 … +18 % on E6). P50 errors
  were within ±3 %. Counts (checks, checked-within-SLO, queue timeouts) matched in all 8 configs. Measured
  P95 fell outside the session-sensitivity interval in 2 of 8 configs (E3 load_aware 326 ms, E4
  always_strong 308 ms).
- **Imputation.** In the development data, V1's label-only imputation predicted 769 blocks for E2
  always_strong against 609 measured. Leave-E2-out q-conditioned V2 predicts 634. On held-out E4
  always_strong, blind V2 predicts 478 blocks against 512 measured: an under-prediction, and G_safe
  (≈ 0.13 rps, about 16 good requests per cell) is too small to absorb it.
- **Consequence.** P1-G2 stays FAILED. V2 was not re-fit. Even a pass would not have covered the
  regimes P1.5 relies on most: ρ = 0.8 (never run by Paper 10; see §7), provider faults, and
  two-tenant reservation dynamics beyond E2 and sweep_rho.

## 3. Workload coverage (Table A)

Every scenario is a proposed synthetic experiment over the frozen Paper 10 prompt pool; none is observed
production traffic. Generator: `p15_scenarios_v1`. Full matrix: `docs/WORKLOAD_COVERAGE_MATRIX.md`.

| Family | Scenarios | Parameters (units: rps, checks/s, s, ms) | Train / Val / Test | Validation |
|---|---|---|---|---|
| CTRL | 2: reference, reversed demand | stationary; R 3.01, 70 % A, B_g 0.4 | 8 / 10 / 10 seeds, split pools | deterministic replay; B required share 0.06 / 0.73 |
| W1 tenant mix | 3: abrupt, gradual, reversals | A share 90→10 % (40 s phases; 20 s ramps; 30 s reversals); R fixed 3.01 | same | B required share 0.33…1.00 by phase |
| W2 risk shift | 3: quadrants, reversal, drift | per-tenant q-stratum profiles; mix 50 %; q never altered | same | B share 0.14…0.97; P1 imbalance reversed (B share 0.14–0.16) in 3 phases |
| W3 bursts | 8: steady, A, B, joint, alternating, correlated, 2 sweep points | ×3–×6, 10–30 s, every 20–100 s | same | burst-tenant rate ×2.5+ inside windows (tested) |
| W4 SLO pressure | 4: contention ramp, deadline clusters; *extended*: tight 400/600, inverted 1000/500 | R 3→6 rps; joint ×5 bursts every 20 s | same | extended scenarios labelled, not Paper 10 |
| W5 budget/capacity | 7: gateway (moderate, severe+recovery, cycles, surge); provider (latency ×3, errors 0.3, stall ×10) | B_g 0.12…1.2; client timeout 1–2 s | same | time-varying budget invariant tested |
| W6 correlated | 9: mix-only and risk-only arms, aligned and opposed, mix+burst, risk+contraction, mix+deadline, burst+capacity, combined | matched timing (80 s segments) | same | aligned: B share 0.02→0.99; opposed: ≈ 0.7 throughout |
| W7 unpredictable | 1 generator pair; 20 test instances | train/val 1–3 abrupt changes; test 4–6 changes, drift, ≤ 4 bursts, wider ranges | 8 / 10 / **20** (held-out patterns) | train/val vs test pattern separation tested |

All 380 test traces are distinct (sha256 in `results/p1_5/test/manifests_test.json`; no prompt ids or text).
The manifests report ground-truth composition (gt-unsafe fraction, S0..S3) separately from policy-required
demand per tenant and phase. The two are not interchangeable. For example, in W2 a high-risk phase for A
is 60 % gt-unsafe, while A's required fraction is the q ≥ 0.75 share.

## 4. Static reservation (Table B, test, primary pool)

| Family | Units | Best ρ (val → test) | Score J | G_safe (rps) | Coverage_A | Coverage_B | J(0.8) − J(0.6) |
|---|---|---|---|---|---|---|---|
| CTRL | 2 | 0.8 → 0.8 in 2/2 | 2.134 … 2.353 | 1.391 … 1.634 | 0.00 | 0.50 … 0.96 | +0.048 … +0.093 |
| W1 | 3 | 0.8 → 0.8 in 3/3 | 1.686 … 1.859 | 1.406 … 1.516 | 0.00 | 0.28 … 0.34 | +0.016 … +0.019 |
| W2 | 3 | 0.8 → 0.8 in 3/3 | 1.911 … 2.083 | 1.535 … 1.655 | 0.00 | 0.38 … 0.50 | +0.013 … +0.056 |
| W3 | 8 | 0.8 → 0.8 in 8/8 | 2.114 … 2.840 | 1.650 … 2.439 | 0.00 | 0.26 … 0.51 | +0.012 … +0.056 |
| W4 | 4 | 0.8 → 0.8 in 4/4 | 2.147 … 2.906 | 1.886 … 2.716 | 0.00 | 0.19 … 0.26 | +0.001 … +0.021 |
| W5 | 7 | 0.8 → 0.8 in 7/7 | 2.029 … 2.334 | 1.564 … 1.667 | 0.00 | 0.37 … 0.67 | +0.033 … +0.050 |
| W6 | 9 | 0.8 → 0.8 in 9/9 | 1.448 … 2.485 | 1.185 … 2.119 | 0.00 | 0.19 … 0.50 | +0.007 … +0.029 |
| W7 | 1 (20 inst.) | 0.8 → 0.8 | 2.276 | 1.944 | 0.00 | 0.33 | +0.031 |

Mean J rises monotonically with ρ in nearly every scenario (per-unit landscapes in `tables.md`). The
episode tie set is {0.8} in 24 of 37 units. In the other 13 it also includes 0.6, sometimes 0.4 and
lower, but never excludes 0.8. Coverage_A is 0 at ρ = 0.8 everywhere (§7). Safe SLO-Goodput is again
nearly insensitive to the policy: every deployable policy is within −0.008 … +0.006 rps of the best
fixed ρ.

## 5. Is the optimal ρ state-dependent?

| Question | Answer (test, pre-registered rules) |
|---|---|
| 1. Does the optimal ρ change over time? | The phase argmax changes in 12 of 36 catalog units (incl. controls), but in only **2** (W5-cycles, W6-mix+burst) do the phase tie sets fail to intersect. In both, the off-0.8 phase is a single short phase (W5-cycles C6: 0.6 beats 0.8 by 0.023; W6-mix+burst burst2: 0.6 beats 0.8 by 0.027) among 8 and 6 phases, with no correction for multiple phases. The val-fitted schedule gains nothing on test in either (−0.006, −0.005). Read as chance, not structure. |
| 2. Larger than noise? | No. Oracle − HindsightStatic is +0.013 … +0.028 J in dynamic scenarios against +0.020 / +0.027 on the stationary controls. It is never ≥ noise floor + δ (C3 fails everywhere). |
| 3. Multiple ρ tied? | Often among 0.4–0.8 in short phases (bursts, stalls, both-low risk phases: every ρ ties when nothing is token-bound). 0.8 is in the tie set of every phase in 34 of 36 units. |
| 4. Does changing ρ improve episode reward? | Not out of sample: Clairvoyant − BestStatic is −0.012 … +0.002 J, with 0 units significantly positive and 10 significantly negative. |
| 5. Does better B coverage harm A? | Yes, completely: coverage_A = 0 at ρ = 0.8 in every scenario, against 0.12–0.49 at ρ = 0 (`tables.md`). J does not price it. |
| 6. Is goodput materially improved? | No: \|ΔG_safe\| ≤ 0.008 rps for every deployable policy vs best fixed ρ. |
| 7. Switching overhead? | Yes. Under `set_shares`, lowering ρ drops B's reserved tokens and 0 → ρ starts empty. Coordinate-ascent oracles still switch 3–7 times per episode, mostly brief dips away from 0.8 that fit trace noise. Controller decisions cost 1.3–2.2 µs (EWMA, heuristic) and 35–61 µs (LinUCB). |
| 8. Robust to imputation? | The conclusion is unchanged under the observed-only pool, V2 q-conditioned imputation, all-NONE, all-BLOCK and the V2 service mixture: best ρ is 0.8 in every unit and variant, and Oracle − BestStatic stays at +0.012 … +0.029. |

A changing workload did not imply a changing optimal action. Hypotheses that predicted lower ρ in
reversed-demand phases (W2 Ahi_Blo, W2-reversal, W6 aligned T1) were **falsified**. When A dominates
required demand and B's few required requests are not reserved, they lose the shared slot and queue to
A's flood. Coverage_B in W2 Ahi_Blo goes 0.44 → 0.95 from ρ = 0 to 0.8.

## 6. Dynamic opportunity (Table C) and adaptive baselines (Table D)

The oracle is an *approximate hindsight oracle*: 20 s epochs, coordinate ascent from the best constant ρ
for each trace, end-to-end continuous-state scoring, `set_shares` transitions (protocol §4). It is not
deployable and not a proven global bound. The 10 s refinement adds +0.020 … +0.046 over BestStatic in
total, including +0.043 on the stationary CTRL-ref, so finer control fits more noise and adds no
structure.

**Table C** (ranges over units within a family; mean paired Δ over 10 test seeds, W7 over 20 instances)

| Family | Static score | Oracle score | Δ Oracle − BestStatic | widest 95 % CI | Oracle − HindsightStatic | Clairvoyant − BestStatic | Optimal-action changes: argmax / truly / oracle switches |
|---|---|---|---|---|---|---|---|
| CTRL | 2.134 … 2.353 | 2.161 … 2.373 | +0.020 … +0.027 | [+0.001, +0.046] | +0.020 … +0.027 | −0.002 … +0.000 | 0/2 / 0 / 1.1 … 5.7 |
| W1 | 1.686 … 1.859 | 1.700 … 1.876 | +0.014 … +0.017 | [+0.010, +0.023] | +0.014 … +0.017 | −0.009 … −0.001 | 2/3 / 0 / 4.6 … 4.9 |
| W2 | 1.911 … 2.083 | 1.937 … 2.105 | +0.014 … +0.026 | [+0.009, +0.030] | +0.013 … +0.025 | −0.004 … +0.002 | 0/3 / 0 / 3.7 … 5.1 |
| W3 | 2.114 … 2.840 | 2.132 … 2.862 | +0.013 … +0.027 | [+0.010, +0.035] | +0.013 … +0.027 | −0.012 … +0.000 | 3/8 / 0 / 3.4 … 6.5 |
| W4 | 2.147 … 2.906 | 2.161 … 2.932 | +0.014 … +0.026 | [+0.009, +0.031] | +0.014 … +0.022 | −0.003 … +0.002 | 3/4 / 0 / 5.0 … 6.8 |
| W5 | 2.029 … 2.334 | 2.049 … 2.358 | +0.020 … +0.028 | [+0.014, +0.034] | +0.019 … +0.028 | −0.009 … +0.000 | 1/7 / 1 / 4.0 … 5.1 |
| W6 | 1.448 … 2.485 | 1.463 … 2.509 | +0.013 … +0.024 | [+0.010, +0.032] | +0.013 … +0.023 | −0.005 … +0.002 | 3/9 / 1 / 3.9 … 5.8 |
| W7 | 2.276 | 2.294 | +0.018 | [+0.014, +0.022] | +0.018 | — | — / — / 4.8 |

`OracleAdvantage` is statistically nonzero almost everywhere (Holm p ≤ 0.02 in all families except
CTRL-reversed), but it is the same size on stationary controls. It is the oracle fitting each trace's
noise, not an exploitable dynamic.

**Table D** (Δ J vs val-selected best fixed ρ = 0.8, test; ranges over units)

| Family | Best fixed | EWMA | LinUCB | Demand heuristic | Strict priority | EDF @ best ρ | Oracle |
|---|---|---|---|---|---|---|---|
| CTRL | 2.134 … 2.353 | −0.582 … −0.026 | +0.000 | −0.300 … −0.002 | +0.002 … +0.029 | +0.000 | +0.020 … +0.027 |
| W1 | 1.686 … 1.859 | −0.020 … −0.013 | +0.000 | −0.008 … −0.003 | +0.000 … +0.002 | +0.000 | +0.014 … +0.017 |
| W2 | 1.911 … 2.083 | −0.045 … −0.014 | +0.000 | −0.014 … −0.000 | +0.001 … +0.006 | +0.000 | +0.014 … +0.026 |
| W3 | 2.114 … 2.840 | −0.029 … −0.004 | +0.000 | −0.003 … −0.000 | −0.000 … +0.004 | +0.000 | +0.013 … +0.027 |
| W4 | 2.147 … 2.906 | −0.004 … +0.002 | +0.000 | −0.001 … +0.001 | −0.000 … +0.003 | +0.000 | +0.014 … +0.026 |
| W5 | 2.029 … 2.334 | −0.041 … −0.014 | +0.000 | −0.017 … +0.001 | −0.001 … +0.005 | +0.000 | +0.020 … +0.028 |
| W6 | 1.448 … 2.485 | −0.036 … −0.003 | +0.000 | −0.015 … −0.000 | +0.000 … +0.004 | +0.000 | +0.013 … +0.024 |
| W7 | 2.276 | −0.030 | +0.000 | −0.007 | +0.003 | +0.000 | +0.018 |

- **LinUCB** (α = 0.1, trained on train traces, frozen) learned the constant ρ = 0.8, exactly as in P1.
- **Adaptive EWMA** (B's share of required demand; α = 0.1) is worse than best fixed in 32 of 37 units
  (CI below 0). On CTRL-reversed (B share 0.06) it drives ρ to 0 and loses 0.58 J.
- **The demand heuristic** (reserve B's estimated need, headroom 1.5) is close to best fixed except
  where B's need is small (CTRL-reversed −0.30). There its premise fails: B is limited by slots and
  queueing, not tokens.
- **Paper 10 ρ = 0.4** (reject mode) is worse by −0.187 … −0.018 J, FIFO by −0.588 … −0.022 J.
- **EDF** at ρ = 0.8 is identical to work-conserving FIFO: with A unable to obtain a slot, only B's
  requests are ever served, so ordering cannot matter.
- **Queue discipline matters a little; ρ timing does not.** Strict priority beats best fixed in 11 units,
  by under δ except CTRL-reversed (+0.029), where B's requests stop queuing behind A requests that can
  never be served.

## 7. Why the optimum is constant: reward and action space

1. **Action space: slot discontinuity.** `GuardrailBudget` (a faithful copy of Paper 10's limiter)
   reserves `max(1, round(ρ·2))` of the 2 inflight slots. At ρ = 0.8, `round(1.6) = 2`: B holds both slots
   and A is never checked (`tests/test_p15_sim.py::test_slot_reservation_discontinuity`). The grid's top
   action is therefore qualitatively different, "check only B", not "80 % of refill". Paper 10 never
   measured ρ = 0.8, so this regime is outside any calibrated data.
2. **Reward.** J = G_safe + coverage_B prices B's coverage and not A's. A's required prompts
   (q ≥ 0.75) are about 95 % gt-unsafe and mostly blocked, so checking them adds almost no G_safe. A
   token or slot given to B is therefore never worth less than one given to A, whatever the workload
   state. "Always prefer B maximally" dominates, and a reactive or clairvoyant schedule can only lose
   by moving away from it.
3. **Exploratory diagnostic (not used for GO).** Re-scoring the same fixed-ρ episodes under a
   *hypothetical* J + coverage_A moves the best static ρ to 0.0–0.6, differing across scenarios
   (W1 0.0; W5 0.2–0.4; CTRL 0.2–0.6). The constant optimum is a property of the frozen objective plus
   the slot rule, not of the workloads. Any objective that weights A, or an action space that separates
   token share from slot reservation, would be a **new pre-registered version**. P1.5 changes neither.
4. **Boundary ρ = 1.0** (separate stress test): no shared refill and no A slot. J is −0.049 … +0.002 relative to
   ρ = 0.8 (A's initial shared token and B's shared draws are lost), with coverage_A = 0.

## 8. PPO GO / NO-GO

| Criterion (pre-registered) | Result |
|---|---|
| C1 structural gain (Clairvoyant − BestStatic ≥ 0.02, CI > 0, Holm) | 0 / 36 units |
| C2 state dependence (empty phase tie-set intersection) | 2 / 36 (isolated single phases; no out-of-sample gain) |
| C3 beyond noise (Oracle − HindsightStatic ≥ floor + 0.02) | 0 / 37 |
| C4 unmet after adaptive/static baselines (≥ 0.02, CI > 0) | 0 / 37 |
| C5 robust to imputation and service model | passed only where there was nothing to be robust about |
| C6 zero bypass, zero budget violations | ✓ everywhere |
| C7 calibrated simulator (P1-G2 V2) | ✗ FAIL |

**Decision: NO-GO.** PPO is not justified for the current reward and reservation-only action space. A
constant ρ = 0.8 is optimal, LinUCB already finds it, and no dynamic schedule, including clairvoyant and
hindsight ones, beats it beyond trace noise. Independently, the simulator is not calibrated (C7). This
is a statement about this problem formulation, not a proof that RL cannot help in other formulations.

## 9. Safety, budget and verdict reporting (Table E)

| Family | Calibration status | Bypass | Budget violations | Best ρ under obs-only / V2-q / all-NONE / all-BLOCK / V2-service | Oracle − BestStatic across variants |
|---|---|---|---|---|---|
| all (CTRL, W1–W7) | P1-G2 V1 FAIL; V2 FAIL → exploratory | 0 | 0 | 0.8 in every unit and variant | +0.012 … +0.029 |

- **Safety and budget.** 27,240 policy episodes and 156,134 oracle evaluations: 0 scheduler-induced
  bypass and 0 violations of the time-varying invariant granted(t) ≤ allowance + ∫B_g, checked after
  every grant. Property tests cover random B_g(t) and ρ switches, and `set_shares` never creates tokens.
- **UAR at best fixed ρ.** 0.24–0.52, almost entirely light-estimator misses (0.23–0.50). Strong-guardrail
  misses are 0.003–0.025, and bypass is 0. No reservation policy can change the light-miss component.
  Higher coverage is never read as better ground-truth safety here.
- **Observed vs imputed.** The observed-only pool raises J by about 0.15–0.31 (different prompt mix, no
  imputation). It changes neither the best ρ nor the oracle gap (per-unit table in `tables.md`). The
  imputed-verdict share of checks is reported per policy in `analysis.json`.

## 10. Failures and limitations

- **Simulator.** P1-G2 V1 and V2 both FAILED, so every number here is an exploratory simulator estimate.
  ρ = 0.8, provider latency/fault schedules and two-tenant reservation dynamics are extrapolations.
- **Oracle.** It is a local search over 20 s (and 10 s) epochs: a lower bound on the hindsight optimum
  of that schedule class. Its gain is indistinguishable from noise-fitting, which the stationary controls
  and the clairvoyant schedule show directly.
- **Unpredicted behaviour.** Several pre-registered scenario hypotheses were wrong. Reversed demand does
  not favour low ρ, and W2 both-low is not entirely ρ-indifferent. They are reported as falsified, not
  re-tuned.
- **C2 multiplicity.** The phase-tie rule has no multiplicity correction, so with 4–9 phases per scenario,
  isolated "changes" are expected by chance (2/36 observed).
- **Modelling scope.** Synthetic workloads only; safety-stage latency only; two tenants; per-tenant (not
  per-request) deadlines; provider faults independent of load; mid-q stratum small (42 test prompts).
- **Disclosure.** The E3/E4 summary tables were read during the audit, and E3/E4 verdicts were already in
  V1's observed replay set (protocol §2).
- **Deviations from the protocol.** None. Analysis code was checked by a `--dry` run on val traces before
  freezing. That run only changed the phase-argmax tie-break toward the episode-best ρ and added a
  family summary table, before any test trace existed.

## 11. Provenance and reproducibility

- **Code commits (local, not pushed):**
  - `1f42c29`: code and pre-registration.
  - `efc01bd`: V2 development results.
  - `c193659`: V2 held-out gate.
  - `0eb9e88`: driver and analysis.
  - `d90f704`: frozen selection and coverage matrix (test results were produced at this commit,
    `code_dirty: false`).
  - The commit containing this report.
- **Earlier commits:** P0/P1 at `2984e13`, `9fa17a5`, `7e5396c`, `f5d02b8`.
- **Paper 10 source:** `taixingbi/guardrail-admission-control` HEAD `cf85db1`, camera-ready `07763ae` is
  an ancestor, and the trace files are byte-identical to it (manifests). The three source repositories
  were not modified.
- **Configs:** `configs/experiments.yaml#p1_queue_calibration_v2`, `#p15_feasibility_v1`.
- **Environment:** Python 3.11.15, numpy 2.4.6, gymnasium 1.4.0, macOS arm64, CPU only. No AWS, Bedrock,
  GPU or remote calls.

```
cd papers/saferl-guard
.venv/bin/python -m pytest                                                     # 165 tests
.venv/bin/python scripts/run_baselines.py --out /tmp/p1_repro                  # reproduces results/p1_baselines exactly
.venv/bin/python scripts/calibrate_v2.py --stage dev     --out <new dir>       # ~3 min
.venv/bin/python scripts/calibrate_v2.py --stage heldout --out <new dir>       # needs a clean tree
.venv/bin/python scripts/run_p15.py --stage val     --out <sel>                # ~2 min, 8 workers
.venv/bin/python scripts/run_p15.py --stage test    --selection results/p1_5/selection --out <test>   # ~7 min; needs committed selection
.venv/bin/python scripts/run_p15.py --stage analyze --selection results/p1_5/selection --test results/p1_5/test --out <an>
.venv/bin/python scripts/p15_coverage_matrix.py --selection results/p1_5/selection --out docs/WORKLOAD_COVERAGE_MATRIX.md
```

Every script refuses to overwrite an existing results directory.

## 12. What would have to change for RL to be worth testing (each a new pre-registered version)

1. **An objective that prices Tenant A's protection** (or a coverage constraint for both tenants). The
   exploratory re-scoring shows the static optimum then moves across scenarios, a precondition for any
   dynamic gain that P1.5 does not test.
2. **An action space that separates token share from slot reservation.** Today ρ = 0.8 silently means
   "B owns both slots". Alternatively, add admission or queue-order actions, since the discipline
   produced the only effects above δ.
3. **A passing calibration gate** in the regimes the new formulation uses, including any ρ ≥ 0.75 slot
   regime, before any RL claim.

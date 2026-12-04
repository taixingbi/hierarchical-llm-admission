# P1.5 experiment design: dynamic workload coverage and adaptive-scheduling feasibility

**Question.** Under realistic non-stationary multi-tenant safety workloads, does the optimal guardrail
reservation ρ change over time, and can dynamic allocation materially beat an optimised static
controller? The answer decides whether the current scheduling problem offers enough dynamic decisions
to justify RL. P1.5 trains no PPO. Pre-registered analysis and decision rules: `docs/P1_5_PROTOCOL.md`.

## 1. Stage A audit (2026-12-04, from code)

| component | state at P1 (`f5d02b8`) | gap for P1.5 | P1.5 change |
|---|---|---|---|
| `workloads/generator.py` | one mix curve, Paper 10 picking rule, global bursts | no per-tenant risk control, no per-tenant bursts, no gradual transitions, no phase ids/manifests | new `workloads/scenarios.py` (generator `p15_scenarios_v1`) and `p15_catalog.py`; P1 generator untouched |
| `env/simulator.py` | queue mode, CRN, `rate_schedule` (gateway B_g) | provider latency/fault changes; time-resolved budget check | opt-in `service_scale_schedule`, `fault_schedule`; budget monitor after every grant; defaults reproduce P1 exactly |
| `scheduler/queueing.py` | paper10_poll, fifo, fifo_wc, priority, weighted_fair | no deadline-aware discipline (W4) | `edf` (earliest absolute deadline, work-conserving) |
| `scheduler/controllers.py` | FixedRho, AdaptiveEWMA (B's *share*), LinUCB | no demand-proportional heuristic | `DemandHeuristic` (B's absolute need / B_g(t)) |
| oracle | none | needed for the upper-bound analysis | `evaluation/p15.py`: schedule controller, approximate hindsight oracle, clairvoyant schedule |
| metrics | episode only | per-phase metrics, timelines, adaptation lag, switching, recovery | `evaluation/p15.run_episode` |
| calibration | V1 FAILED (13/16 observed, 9/16 blind) | session latency shift, imputation selection bias | `env/models_v2.py`, `evaluation/calibration_v2.py`; E3/E4 held out |
| `shield/`, `GuardrailBudget` | property-tested | none | unchanged; new property tests (time-varying B_g, set_shares never creates tokens, ρ = 1.0, slot rule) |

Limitations recorded at audit:

1. **Slot discontinuity.** ρ = 0.8 reserves both inflight slots for B (`max(1, round(0.8·2)) = 2`), so A
   is never checked; ρ = 0.6 reserves one. P1's "best ρ = 0.8 everywhere" is therefore "check only B",
   in a regime Paper 10 never measured (its ρ sweep stopped at 0.6).
2. **Reward asymmetry.** J weights coverage_B but not coverage_A. A token spent on B adds coverage
   (1/N_B,req) plus goodput if allowed; a token spent on A adds goodput only, and A's required prompts
   (q ≥ 0.75) are ≈ 95 % gt-unsafe in every split and mostly blocked. Prediction (not assumed): J is
   flat or rising in ρ whenever B has unserved required demand, so a changing workload need not change
   the optimal action.
3. Safety-stage latency only (no generation backend); two tenants; ρ is the only control besides the
   queue discipline.
4. The mid-q stratum (0.40 ≤ q < 0.75) is small (134 / 44 / 42 prompts in train / val / test); mid-heavy
   profiles resample prompts.
5. The observed-verdict pool is a biased subset (prompts Paper 10 checked). Imputation sensitivity covers
   this (V1, V2-q, all-NONE, all-BLOCK).

## 2. System model

As P1 (`docs/EXPERIMENT_DESIGN.md`): arrivals → per-request `DeadlineQueueScheduler(refill)` → shield →
token buckets (B_g, ρ) + 2 inflight slots → serialised guardrail → shield verdict gate. A reservation
controller sets ρ every 5 s from the past window only. P1.5 adds time-varying B_g (gateway), provider
service-time scaling and error injection (provider), per-scenario deadlines (W4 extended), and EDF.

Gateway vs provider changes are separate mechanisms: B_g(t) changes token refill (`set_rate`, never
creates tokens; invariant granted(t) ≤ allowance + ∫B_g); provider changes alter service time, timeouts
and errors but not the token budget. Errors and timeouts fail closed (REJECT) after consuming a token.

## 3. Workload families

Seven families plus stationary controls; full matrix in `docs/WORKLOAD_COVERAGE_MATRIX.md`.

| family | what varies | anchor |
|---|---|---|
| CTRL | nothing (noise floor); reversed-demand static counterpart | Paper 10 E2 |
| W1 tenant mix | A share 90→10 % (abrupt, gradual, reversals), total rate fixed | E2 mixes 90..30 % |
| W2 risk | per-tenant q-stratum profiles (4 quadrants, reversal, drift), mix fixed | E3/E4 demand steps |
| W3 bursts | slots vs Poisson, isolated A/B, joint, alternating, correlated, 3-point duration/intensity/spacing sweep | P1 burst ×3 |
| W4 SLO pressure | contention ramp, deadline clusters (primary); tight and inverted deadlines (extended) | Paper 10 deadlines |
| W5 budget/capacity | gateway: moderate, severe + gradual recovery, cycles, surge; provider: latency ×3, errors, stall | P1 contraction |
| W6 correlated | matched mix/risk arms (aligned and opposed), mix+burst, risk+contraction, mix+deadline, burst+capacity, combined | — |
| W7 unpredictable | random change points, held-out patterns and ranges for test | — |

Risk shifts never relabel prompts or change q: they reweight sampling across the frozen q strata
low (< 0.40), mid (0.40–0.75, required for B only), high (≥ 0.75, required for both). Manifests report
both ground-truth composition (gt-unsafe fraction, S0..S3) and policy-required demand per tenant and phase.

## 4. Analysis design

1. **Static landscape.** Every fixed ρ on identical matched traces; best ρ chosen on val; test reported
   separately; episode tie sets.
2. **Phase landscape.** Phase J for each fixed ρ (continuous-state runs); phase argmax and phase tie sets;
   *optimal ρ truly changes* only if no single ρ is tied-best in every phase.
3. **Dynamic opportunity**, decomposed on test:
   `DynamicOracle − BestStatic = (HindsightStatic − BestStatic) [selection + noise] + (DynamicOracle − HindsightStatic) [dynamic hindsight]`,
   and separately `Clairvoyant − BestStatic` [structural, fitted on val]. Stationary controls give the
   noise floor of the dynamic-hindsight term.
4. **Adaptive baselines** against the same references, with adaptation lag, switching and overhead.
5. **Robustness** to imputation (observed-only, V2-q, all-NONE, all-BLOCK) and service model.
6. **GO/NO-GO** by the pre-registered criteria C1–C7.

## 5. Threats to validity

- Oracle is a local search (bounded/approximate), so `OracleAdvantage` may understate the true hindsight
  optimum; the 10 s refinement measures how much finer control adds.
- The hindsight oracle fits trace noise; the stationary controls and the clairvoyant schedule separate
  that from structure.
- Simulator calibration: see P1-G2 V2. ρ = 0.8 and provider-fault regimes are outside calibrated data.
- Synthetic workloads are proposed stress cases, not observed production traffic.

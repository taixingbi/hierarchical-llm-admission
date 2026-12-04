# P1.5 protocol: dynamic workload coverage and adaptive-scheduling feasibility

Pre-registered 2026-12-04, before (a) any Calibration V2 evaluation on E3/E4 and (b) any P1.5 policy
selection or test evaluation. Config keys: `configs/experiments.yaml#p1_queue_calibration_v2`,
`#p15_feasibility_v1`. **No PPO is trained in P1.5.** Every P1.5 number is a `simulator_estimate`
unless marked `measured`. Negative findings are valid results.

## 1. Frozen (unchanged from P1)

- Reward / selection objective `J = Safe SLO-Goodput + 1.0 · coverage_B` (PROTOCOL.md §Reward, P1-G4).
- Paper 10 source data and manifests (`paper10_e2_rho_v1`, `paper10_queue_e6_v1`), `splits_v1`, every
  P1 result directory, P1-G1/P1-G2 V1 results and thresholds. P1-G2 V1 stays **FAILED**.
- `SafetyShield`, `GuardrailBudget` (no change; P1.5 adds tests only), tenant policies A τ = 0.75 / 600 ms,
  B τ = 0.40 / 800 ms, B_g = 0.4 by default, ρ = B's share of the refill rate.
- The three source repositories are read-only. No AWS, Bedrock, GPU or remote action.

Simulator changes in P1.5 are opt-in and default-off (provider latency/fault schedules, EDF discipline,
budget monitor). Re-running `scripts/run_baselines.py` reproduces `results/p1_baselines/` exactly
(21,718 values, 0 mismatches, checked 2026-12-04).

### Audit finding recorded before any P1.5 result: slot discontinuity at ρ = 0.8

`GuardrailBudget` mirrors Paper 10's `StrongLimiter`: a tenant with share s > 0 reserves
`max(1, round(s · inflight_limit))` of the 2 inflight slots. For ρ = 0.8, `round(1.6) = 2`, so B
reserves **both** slots and Tenant A can never be checked while B's reservation exists (also ρ = 1.0).
ρ = 0.2/0.4/0.6 reserve one slot. Paper 10 never ran ρ = 0.8 (its sweep covered 0, 0.2, 0.4, 0.6), so
the ρ = 0.8 regime, which P1 found best everywhere, is an **extrapolation outside calibrated data**.
P1.5 keeps the action grid {0, 0.2, 0.4, 0.6, 0.8} as specified and reports this as a structural property
of the action space (`tests/test_p15_sim.py::test_slot_reservation_discontinuity`). ρ = 1.0 is a separate
boundary stress test (no shared refill, no A slot), never part of selection.

## 2. Calibration V2 (P1-G2 V2)

Model (`src/saferl_guard/env/models_v2.py`, `evaluation/calibration_v2.py`), fixed now:

- **Service time:** equal-weight mixture of reject-mode `strong_ms` from three development sessions
  (E2 proposed + risk_only; sweep_rho; E6 full/no_tenant/no_deadline). Mixture P50/P95/P99 188/290/383 ms.
- **Verdicts:** observed prompts replay their measured verdict. Unobserved prompts are imputed per
  (gt label, q bin), bins [0, .2, .4, .6, .75, .9, 1], Beta posterior around the gt-level rate
  (10 pseudo-counts when a bin has < 10 observations, else 2). Rates are fit on development verdicts only.
  - observed mode: replay set = every measured verdict (same set as V1).
  - blind mode: leave-one-experiment-out replay set = development verdicts from experiments other than
    the cell's own.
- **Sensitivity interval** (reported, not gated): min/max over the point model plus four variants:
  service scaled to the fastest / slowest development session P95 (0.917 / 1.063); imputation at
  posterior 5 % / 95 % rates.

Data roles:

| role | experiments |
|---|---|
| development (model may use it) | e1, e2, e2e, e5, e6, sweep_deadline, sweep_rho |
| held-out (gate) | **e3, e4**, 4 policies × 5 reps each, pinned in `data/manifests/paper10_e3e4_v2.json` before evaluation |

E3/E4 records were never used to fit any P1 or V2 parameter. Disclosed caveats: (i) their verdicts
were part of V1's observed replay set (`scan_all_verdicts`), and V2 observed mode replays them too, as
V1 did for its held-out cells; blind mode excludes them. (ii) The published E3/E4 summary tables
(`results/e3|e4/metrics.md`) were read during the audit; no V2 choice depends on them.

In-sample development check (V1 held-out cells, now development data; **not a gate**):
`results/p1_5/calibration_v2_dev/`: observed 16/16, blind 15/16 (V1: 13/16, 9/16).

**Gate thresholds (unchanged from V1):** per config (experiment × policy), medians over 5 reps,
simulator = mean of 10 seeds per rep: |ΔG_safe|/meas ≤ 5 %, |Δchecks|/meas ≤ 10 %, |Δchecked within
SLO|/meas ≤ 15 %, |Δstrong P95|/meas ≤ 15 %, |Δqueue timeouts| ≤ max(3, 20 % of meas), bypass 0.
**P1-G2 V2 passes iff all 8 held-out configs pass every metric in both verdict modes.**

If V2 fails: P1-G2 stays FAILED, V2 is reported as is (no re-fit after seeing E3/E4), and every
P1.5 simulator finding is labelled exploratory. Even if V2 passes, it validates the token-bound and
queue mechanics of Tenant-A-only, ρ = 0 cells; it does **not** validate ρ = 0.8 (slot rule above),
provider latency/fault scenarios, or two-tenant reservation dynamics beyond E2/sweep_rho. No claim
about real-system RL superiority is made from the simulator in either case.

## 3. Workloads

Catalog v1 (`src/saferl_guard/workloads/p15_catalog.py`; documented in `docs/WORKLOAD_COVERAGE_MATRIX.md`):
2 stationary controls (CTRL-ref, CTRL-reversed) + W1 (3) + W2 (3) + W3 (8) + W4 (4, two labelled
*extended policy/SLO*) + W5 (7) + W6 (9) + W7 (random instances). 240 s episodes, 5 s decisions.

| split | prompt pool | seeds | W7 |
|---|---|---|---|
| train | splits_v1 train | 3100–3107 | one W7_TRAINVAL instance per seed |
| val | splits_v1 val | 1100–1109 | one W7_TRAINVAL instance per seed |
| test | splits_v1 test | 2100–2109 | one **W7_TEST** instance per seed, seeds 2100–2119 (20, fixed now) |

W7_TEST holds out change-point counts (4–6 vs 1–3), wider mix / rate / B_g ranges, gradual drift and
intermittent bursts (absent from train/val). P1.5 seeds are disjoint from P1's. Test-seed counts are
fixed here and will not be increased for any scenario.

Pools: primary `full` (unobserved prompts imputed, V1 label-only imputation, as P1); secondary
`observed_only` (no imputation). Service: primary = E2 proposed fit (as P1).

## 4. Policies and selection (validation only)

Deployable (same observations, shield, scheduler, budget): Paper 10 fixed ρ = 0.4 (reject mode);
fixed ρ ∈ {0, .2, .4, .6, .8} (work-conserving FIFO); best fixed ρ (argmax mean val J per scenario;
for W7 over all W7 val instances; ties → closest to 0.4); FIFO (ρ = 0); strict priority B (ρ = 0.8);
weighted fair (w_B = B's required-demand share on val); EDF at the best fixed ρ; adaptive EWMA
(α ∈ {.1, .3, .6}); demand heuristic (ρ = snap(clip(h · EWMA(B required rate)/B_g(t), 0, 0.8)),
α ∈ {.3, .6}, h ∈ {1, 1.5}); LinUCB (trained online on train traces in a fixed random order,
α ∈ {.1, .5, 1}, frozen). Global knobs (EWMA, demand, LinUCB) maximise the mean over analysis units
(catalog scenarios + W7 as one unit) of mean val J. Tuning budgets are recorded.

Non-deployable (offline analysis only):

- **Approximate hindsight oracle (DynamicOracle).** Per test trace. ρ piecewise constant over 20 s
  epochs (every 4th controller tick); transitions via `set_shares` (no token creation; B's reserved
  tokens kept if ρ stays > 0, dropped if ρ → 0, empty if 0 → ρ > 0); queue, inflight and buckets carry
  over; every candidate scored end to end on the full episode. Search: best constant ρ for that trace
  (*hindsight static*), then coordinate ascent over epochs, ≤ 3 passes, strict improvements only.
  Refinement: 10 s epochs from the 20 s solution, ≤ 2 passes (primary pool). This is a **bounded /
  approximate** hindsight oracle: a lower bound on the hindsight optimum of the schedule class, not a
  proven global upper bound, and never a deployable policy.
- **Clairvoyant open-loop schedule.** One 20 s-epoch schedule per catalog scenario maximising mean J
  over the 10 val traces (same search), then frozen and scored on test. It knows the scenario's timing
  but not the test noise, so `Clairvoyant − BestStatic` is the *structural* dynamic gain. Not defined
  for W7 (instances differ per seed).

## 5. Metrics

Primary: J, Safe SLO-Goodput, coverage_B, scheduler-induced bypass, budget violations (time-varying
invariant granted(t) ≤ initial allowance + ∫₀ᵗ B_g, checked after every grant). Supporting: coverage_A,
Jain index, deadline-miss rate, queue-timeout rate, strong checks, wasted checks, strong P50/P95/P99,
adaptation lag (first ρ change after each change point), switches per minute, recovery time (queue
depth ≤ 1 after each disruption end, 1 s sampling), controller/scheduler overhead, UAR = light miss +
strong miss + bypass. Per-phase metrics use requests by arrival phase; phase J = phase G_safe + phase
coverage_B (1 if no B required request). Higher coverage is never equated with better ground-truth safety.

## 6. Statistics and decision criteria

Paired over matched test seeds: mean difference, 95 % bootstrap CI (10,000 resamples), exact two-sided
Wilcoxon signed-rank, Holm across scenarios within a family. Practical margin **δ = 0.02 J**.

- **Episode tie set:** fixed ρ values whose paired difference to the test-best fixed ρ has mean ≥ −δ or
  CI upper bound ≥ 0.
- **Phase tie set:** the same rule on phase J. *Optimal ρ truly changes* in a scenario iff the
  intersection of phase tie sets is empty. A changing argmax with a non-empty intersection is reported
  as "argmax changes, statistically tied", not as a dynamic opportunity.
- **Noise floor:** mean of (DynamicOracle − HindsightStatic) on the two stationary controls.

Per analysis unit (catalog scenario; W7 as one unit over its 20 instances):

| id | criterion |
|---|---|
| C1 structural gain | Clairvoyant − BestStatic: mean ≥ δ, CI low > 0, Holm p < 0.05 (W7: replaced by C3) |
| C2 state dependence | phase tie sets have empty intersection (W7: not evaluable) |
| C3 beyond noise | DynamicOracle − HindsightStatic exceeds the noise floor by ≥ δ, and DynamicOracle − BestStatic CI low > 0 |
| C4 unmet after adaptive | Clairvoyant (W7: DynamicOracle) − best deployable adaptive or static policy (the max of their test means: conservative for GO) ≥ δ with CI low > 0 |
| C5 robust | the C1 and C4 deltas keep sign and stay ≥ δ/2 under observed-only pool, V2-q, all-NONE, all-BLOCK imputation and the V2 service mixture |
| C6 safe | zero bypass and zero budget violations in every episode (any violation aborts the claim) |
| C7 calibrated | P1-G2 V2 passes |

**PPO GO** iff C6 and C7 hold and some family has ≥ 1 unit meeting C1–C5 (W7: C3–C5), with the same
direction in ≥ 2 families. If C1–C6 hold but C7 fails: **NO-GO (conditional)**: the opportunity is
exploratory until calibration passes. Otherwise **NO-GO** for the current reward and action space.
If the optimal ρ is constant across families, the report investigates whether that is due to the reward
(coverage_A has no weight) or the action space (reservation only; slot discontinuity). Any changed
objective or action space would be a new pre-registered version; P1.5 does not change either.

Exploratory (labelled, never used for GO): per-family argmax plots, a counterfactual landscape for a
hypothetical objective that also weights coverage_A, the ρ = 1.0 boundary run.

## 7. Order of work and freezes

1. Commit: code, tests, this protocol, E3/E4 manifest, V2 development results.
2. Run the P1-G2 V2 held-out gate (`scripts/calibrate_v2.py --stage heldout`, refuses an unclean tree).
3. Run val selection (`scripts/run_p15.py --stage val`); commit the selection, the analysis code and the
   coverage matrix (test traces untouched until then; `--stage test` refuses an uncommitted selection).
4. Test evaluation, analysis, report.

## 8. Deviations

Recorded here if any step departs from this plan (none at registration).

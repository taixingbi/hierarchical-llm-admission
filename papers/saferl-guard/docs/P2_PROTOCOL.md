# P2 protocol (pre-registered 2026-12-04, before any P2 validation or test evaluation)

Config: `configs/experiments.yaml#p2_feasibility_v1`. Driver: `scripts/run_p2.py`. Analysis:
`scripts/p2_analysis.py`. Both were checked by a `--dry` run on val traces only, before this
registration. **No PPO / RL training in P2.**

## 1. Frozen and preserved

- All P1/P1.5 results, documents, objectives (J_v1), the ρ grid, gates and calibration outcomes.
  P1-G2 stays **FAILED** (V1: 13/16, 9/16; V2: held-out observed 8/8, blind 7/8).
- The P1.5 workload catalog, seeds, pools, frozen q, tenant thresholds and reference SLOs.
- `SafetyShield`; `GuardrailBudget` (V1) is unchanged and remains the default.

## 2. Gates

| gate | requirement | status |
|---|---|---|
| P2-G0 protocol frozen | RQs, formulation, objective, threshold rule, baselines, criteria and splits committed before evaluation | this commit |
| P2-G1 resource separation | budget and concurrency independently modelled; property tests (tests/test_p2_resources.py) pass; P1 and P1.5 reproduce | pass at registration: 202 tests; P1 0/21,669 mismatches; P1.5 val selection identical. Re-checked on test via the V1-model reference runs (must match P1.5 exactly) |
| P2-G2 simulator validity | decoupled correctness checks pass; calibration uncertainty assessed (§6 variants); known failures disclosed | assessed in the report; it cannot turn P1-G2 into a pass |
| P2-G3 non-RL feasibility | full baseline comparison, fairness feasibility, static/dynamic gap with paired uncertainty | report |
| P2-G4 decision | GO/NO-GO for future RL; no training | report |

No gate is loosened after held-out outcomes are seen.

## 3. Splits

The same as P1.5. Train is not used (no learned policy in P2). Validation: 10 seeds per catalog
scenario plus 10 W7_TRAINVAL instances, used for thresholds, configuration selection, heuristic knobs
and clairvoyant schedules. Test: 10 seeds per catalog scenario plus 20 W7_TEST instances, untouched
until the selection is committed. `run_p2.py --stage test` refuses an uncommitted selection or an
unclean tree.

## 4. Thresholds (fairness constraints), chosen on validation

From the val mean coverage of the 42 static configurations at C_g = 2, per analysis unit (36 catalog
scenarios + W7 pooled):

- **Primary rule:** choose (c_A, c_B) on the grid {0, 0.05, …, 1} maximising c_A + c_B subject to
  c_B ≥ c_A (B is the sensitive tenant) and *feasibility on ≥ 90 % of val units*. A unit is feasible
  if some static configuration meets both floors in the val mean. Ties go to the larger c_B, then the
  larger c_A. Then subtract a margin of 0.05 from each, which absorbs val → test noise and leaves room
  to optimise goodput.
- **Secondary (exploratory) rule, "tight":** the same with ≥ 50 % of val units and no margin. It tests
  whether binding constraints create a dynamic opportunity. Secondary results never trigger GO on
  their own.

The rule is fixed here; the resulting values are recorded in `results/p2/selection/selection.json` and
committed before test.

## 5. Score, selection, oracle

- `S = G_safe − 10·(max(0, c_A − cov_A) + max(0, c_B − cov_B))` (rps). Coverage is per episode; a tenant
  with no required request counts as covered.
- Selection (per unit, val, per C_g): maximise mean G_safe among configurations meeting both thresholds
  in the val mean; otherwise use the fallback argmax min(cov_A/c_A, cov_B/c_B). Ties in G go to ρ
  closer to 0.4. Global knobs: demand heuristic (α ∈ {.3, .6} × h ∈ {1, 1.5}); tracker
  (m ∈ {0, .05} × step ∈ {.2, .4}), chosen by mean val S over units.
- Oracle: per test trace, ρ ∈ {0, .2, .4, .6, .8, 1.0}, 20 s epochs, at the unit's optimised-static
  discipline. Search starts from the best constant ρ for that trace, then coordinate ascent on S,
  ≤ 3 passes. Transitions via `set_shares` (no token creation), with queue, slots and buckets carried
  over and full-episode scoring. **Non-causal, offline only; an approximate lower bound on the
  hindsight optimum.**
- Clairvoyant: one schedule per catalog unit maximising mean val S over 10 val traces, then scored on
  test.

## 6. Statistics, variants and decision criteria

Paired over matched test traces:
- mean difference with a 95 % bootstrap CI (10,000 resamples);
- exact Wilcoxon signed-rank;
- Holm correction within family.

Practical margin **δ = 0.02 rps of S**. Phase tie sets use the P1.5 rule: mean ≥ −δ or CI upper ≥ 0.
The noise floor is the mean of (oracle − hindsight static) on the stationary controls.

Robustness variants (C_g = 2, primary thresholds):
- observed-only pool;
- V2 q-conditioned imputation;
- all-NONE and all-BLOCK imputation;
- V2 session-mixture service;
- service × 0.917 and × 1.063;
- API lock on;
- borrow none.

Each variant re-evaluates the deployable baselines, the static ρ grid at the optimised discipline, and
the clairvoyant and oracle schedules.

Per analysis unit:

| id | criterion |
|---|---|
| C1 structural | clairvoyant − optimised static ≥ δ, CI low > 0, Holm p < 0.05 (W7: not defined) |
| C2 state dependence | phase tie sets on S have an empty intersection (W7: not defined) |
| C3 beyond noise | oracle − hindsight static ≥ noise floor + δ, and oracle − optimised static CI low > 0 |
| C4 unmet after heuristics | clairvoyant (W7: oracle) − best deployable baseline (max test mean among baselines 1–9) ≥ δ, CI low > 0 |
| C5 robust | the C1 and C4 deltas stay ≥ δ/2 under every variant |
| C6 safe | zero bypass, budget and concurrency violations in every episode, every C_g |
| C7 calibrated | P1-G2 passes (currently FAILED; no new calibration gate is registered in P2) |

**Decision.**
- **GO** iff C6 and C7 hold, and ≥ 1 unit meets C1–C5 (W7: C3–C5), in ≥ 2 families, under the primary
  thresholds.
- If C1–C6 hold but C7 fails: NO-GO (conditional on calibration).
- Otherwise: **NO-GO**.

The secondary tight-threshold results can only produce hypotheses for a future pre-registered version.

## 7. Reporting

- Phase-level and full-episode results.
- Observed-only vs imputed verdicts.
- Feasibility separately from performance.
- Per-tenant coverage, never folded into an aggregate.
- Jain's index only as a supporting metric.
- J_v1 only as a labelled diagnostic.
- Evidence classes as in `docs/PROTOCOL.md`.

## 8. Deviations

None at registration.

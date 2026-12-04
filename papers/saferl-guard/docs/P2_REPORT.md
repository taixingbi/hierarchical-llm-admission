# P2 report: fairness-constrained safety scheduling with decoupled budget and concurrency (2026-12-04)

**Bottom line.**

- **RQ1: yes.** Decoupling the invocation budget from inflight concurrency removes the ρ = 0.8
  monopoly. On identical traces, Tenant A's required-strong coverage at ρ = 0.8 goes from 0.00 (V1
  model, every unit) to 0.15–0.53.
- **RQ2: no.** Queue discipline barely matters. FCFS, work-conserving FCFS and EDF produce identical
  results in all 37 units.
- **RQ3: no.** The decoupled problem has almost no trade-off structure: across 42 static
  configurations the Pareto frontier spans ≤ 0.10 in coverage and ≤ 0.005 rps in Safe SLO-Goodput.
- **RQ4: no.** Under the pre-registered constrained objective no adaptive policy, clairvoyant schedule
  or hindsight oracle beats the validation-optimised static policy beyond noise in any unit.
- **RQ5: NO-GO.** RL is not justified for this formulation. Hard safety held throughout: zero
  bypass, zero budget and zero concurrency violations across 135,820 test episodes and 760 oracle
  searches, at every C_g ∈ {1, 2, 4, 8}.

All numbers are **simulator_estimate** and exploratory, because P1-G2 remains FAILED. Per-unit tables:
`results/p2/analysis/tables.md`. No PPO or other RL policy was trained.

## 1. Gates

| gate | result | evidence |
|---|---|---|
| P2-G0 protocol frozen | pass: RQs, formulation, objective, threshold rule, baselines, criteria, splits committed (`4d60b50`) before any P2 evaluation | `docs/P2_*.md` |
| P2-G1 resource separation | pass: `DecoupledBudget`; 37 new property and unit tests (202 total pass); P1 reproduces (0 / 21,669 mismatches); P1.5 val selection identical; the P2 code path re-run on the V1 model reproduces P1.5 test values (7,600 values, 0 mismatches) | `tests/test_p2_resources.py`, Table 1 |
| P2-G2 simulator validity | pass as an assessment, not a calibration: decoupled correctness checks hold; 9 calibration-uncertainty variants run; P1-G2 still FAILED and disclosed | Table 6, §7 |
| P2-G3 non-RL feasibility | pass: 9 baselines + clairvoyant + oracle; feasibility per unit; paired CIs | Tables 2–5 |
| P2-G4 decision | **NO-GO** for future RL on this formulation | Table 7, §8 |

Selection was frozen at `e019257`; test results were produced at that commit (`code_dirty: false`).

## 2. What changed (rationale: `docs/P2_PROBLEM_FORMULATION.md`)

The audit of the V1/Paper 10 limiter found:
- **F1:** ρ also partitions slots, `max(1, round(ρ·2))`.
- **F2:** the API lock gives effective concurrency 1.
- **F3:** reserved refill is lost after the owner's first request.
- **F5, found by a P2 property test:** without the lock, a client timeout would let more than C_g
  provider calls run at once.

P2's `DecoupledBudget` fixes these as follows:
- tokens (B_g, ρ split, burst 1, no token creation, cumulative invariant) are independent of C_g
  shared slots;
- the explicit borrow rule is `idle` (borrow another tenant's reserved token only when it has nothing
  waiting);
- abandoned calls keep their slot until the provider finishes.

The V1 model stays the default.

## 3. Thresholds (pre-registered rule, validation only)

| set | rule | c_A | c_B | val units with a feasible static config |
|---|---|---|---|---|
| **primary** | max c_A + c_B, c_B ≥ c_A, feasible on ≥ 90 % of val units, minus 0.05 | **0.15** | **0.15** | frontier 0.20/0.20 on 34/37 |
| tight (secondary, exploratory) | same, ≥ 50 %, no margin | 0.30 | 0.30 | 19/37; 18 units need the conservative fallback |

The frontier sits at about 0.2 because, at B_g = 0.4 against 0.8–2 rps of required demand, total
coverage is capped near B_g / demand. No threshold pair is both feasible almost everywhere and binding
almost everywhere, and the primary set is slack in most units (36 of 37 have ≥ 39 of 42 configurations
feasible on val).

## Table 1 — Resource model validation

| C_g | test episodes (static grid) | max simultaneous executions ≤ C_g | bypass + budget + concurrency violations | guardrail utilisation (opt static) |
|---|---|---|---|---|
| 1 | 15,960 | ✓ (max 1) | 0 | 0.050 – 0.155 |
| 2 | 15,960 | ✓ (max 2) | 0 | 0.024 – 0.085 |
| 4 | 15,960 | ✓ (max 2) | 0 | 0.012 – 0.042 |
| 8 | 15,960 | ✓ (max 2) | 0 | 0.006 – 0.021 |

RQ1, the same traces and ρ with work-conserving FCFS (range over 37 units):

| ρ | coverage_A V1 → decoupled | coverage_B V1 → decoupled | G_safe V1 → decoupled |
|---|---|---|---|
| 0.0 | 0.12–0.49 → 0.12–0.49 | 0.16–0.54 → 0.16–0.54 | identical |
| 0.4 | 0.10–0.44 → 0.14–0.55 | 0.18–0.79 → 0.16–0.57 | 1.179–2.720 → 1.183–2.717 |
| 0.8 | **0.00 → 0.15–0.53** | 0.19–0.96 → 0.16–0.57 | 1.185–2.716 → 1.184–2.718 |

- **H1 confirmed.** A is never starved.
- **H2 confirmed.** Once slots no longer encode the reservation and idle tokens may be borrowed, ρ
  hardly moves coverage. B's high V1 coverage at ρ = 0.8 came from holding both slots, not from the
  token share.

## Table 2 — Fairness feasibility (primary, C_g = 2)

| | result |
|---|---|
| units where the optimised static is feasible on val / on test (mean coverage) | 37 / 37, 37 / 37; no fallback needed |
| static configurations feasible on test | 42/42 in 36 units; 9/42 in W4-clusters |
| per-episode satisfaction of the optimised static | 1.00 in 31 units; 0.5–0.9 in W4-clusters, W4-contention, W4x-tight, W6-combined, W6-mix+deadline, W7 |
| hindsight oracle per-episode satisfaction | 1.00 except W7 (0.90) |
| tight set (secondary) | optimised static feasible on test in 13 / 37 units; 18 infeasible on val already |

## Table 3 — Per-tenant coverage (test means, range over the family's units)

| family | Paper 10 ρ=.4 A / B | opt static A / B | deadline-aware tracker A / B | oracle A / B | V1 model ρ=.8 A / B |
|---|---|---|---|---|---|
| CTRL | 0.29–0.38 / 0.30–0.37 | 0.29–0.42 / 0.33–0.37 | 0.29–0.37 / 0.35–0.41 | 0.30–0.38 / 0.39 | 0.00 / 0.50–0.96 |
| W1 | 0.42–0.50 / 0.23–0.28 | 0.41–0.46 / 0.24–0.30 | 0.42–0.49 / 0.25–0.30 | 0.38–0.45 / 0.25–0.30 | 0.00 / 0.28–0.34 |
| W2 | 0.29–0.34 / 0.29–0.34 | 0.27–0.34 / 0.32–0.36 | 0.30–0.31 / 0.31–0.36 | 0.27–0.33 / 0.32–0.36 | 0.00 / 0.38–0.50 |
| W3 | 0.27–0.36 / 0.21–0.39 | 0.26–0.35 / 0.23–0.43 | 0.24–0.32 / 0.22–0.43 | 0.24–0.35 / 0.22–0.43 | 0.00 / 0.26–0.51 |
| W4 | 0.16–0.24 / 0.16–0.22 | 0.17–0.26 / 0.17–0.23 | 0.14–0.35 / 0.17–0.23 | 0.19–0.25 / 0.16–0.23 | 0.00 / 0.19–0.26 |
| W5 | 0.29–0.52 / 0.27–0.52 | 0.26–0.54 / 0.30–0.57 | 0.26–0.52 / 0.29–0.55 | 0.25–0.51 / 0.29–0.58 | 0.00 / 0.37–0.67 |
| W6 | 0.24–0.54 / 0.15–0.42 | 0.22–0.52 / 0.16–0.43 | 0.21–0.54 / 0.16–0.44 | 0.22–0.55 / 0.16–0.43 | 0.00 / 0.19–0.50 |
| W7 | 0.31 / 0.23 | 0.29 / 0.27 | 0.27 / 0.26 | 0.28 / 0.26 | 0.00 / 0.33 |

Per-tenant coverage is reported directly. Jain's index (0.87–1.00) is supporting only.

## Table 4 — Goodput, deadlines, latency (opt static, test; family ranges)

| family | G_safe (rps) | Δ G_safe, any deployable policy | deadline-miss rate | queue t/o rate | strong P50 / P95 / P99 ms | guardrail util. | budget util. |
|---|---|---|---|---|---|---|---|
| CTRL | 1.390–1.635 | −0.002 … +0.001 | 0.62–0.71 | 0.27–0.28 | 226–236 / 554–617 / 657–755 | 0.03 | 0.77–0.83 |
| W1 | 1.406–1.517 | −0.003 … +0.001 | 0.68–0.73 | 0.24–0.25 | 226–237 / 678–702 / 772–799 | 0.03 | 0.78–0.83 |
| W2 | 1.535–1.655 | −0.003 … +0.002 | 0.68–0.71 | 0.00–0.26 | 225–240 / 682–711 / 777–799 | 0.03 | 0.73–0.85 |
| W3 | 1.647–2.435 | −0.005 … +0.005 | 0.61–0.76 | 0.01–0.29 | 218–267 / 655–730 / 766–806 | 0.03 | 0.81–0.84 |
| W4 | 1.879–2.717 | −0.001 … +0.005 | 0.77–0.84 | 0.00–0.26 | 229–351 / 530–778 / 605–873 | 0.04 | 0.83–0.89 |
| W5 | 1.561–1.667 | −0.005 … +0.002 | 0.45–0.72 | 0.00–0.28 | 209–441 / 593–1013 / 723–1212 | 0.02–0.09 | 0.61–0.82 |
| W6 | 1.186–2.118 | −0.004 … +0.003 | 0.56–0.82 | 0.00–0.27 | 218–478 / 612–1031 / 715–1246 | 0.03–0.07 | 0.62–0.88 |
| W7 | 1.945 | −0.005 … +0.000 | 0.74 | 0.23 | 240 / 681 / 780 | 0.04 | 0.78 |

- Wasted checks are 0.5–15 per episode; the high values are in provider-latency scenarios.
- Controller overhead is 1.5–2.1 µs per decision.
- UAR is light-miss 0.23–0.50, strong-miss 0.008–0.027 and bypass 0. Higher coverage is not read as
  higher ground-truth safety.
- Deadline misses are high under every policy because the budget (0.4 checks/s) is below required
  demand in 125 of 153 test phases (> 2·B_g).

**RQ2 (queue disciplines, each at its val-selected ρ).**
- FCFS, work-conserving FCFS and EDF produce *identical* episodes in all 37 units.
- Strict priority and weighted fair shift coverage between tenants (A −0.10 … +0.04, B −0.02 …
  +0.06) with |Δ deadline-miss| ≤ 0.023 and |Δ G_safe| ≤ 0.003.
- The reason is structural (inferred, then checked). With B_g = 0.4 a token refills every 2.5 s,
  while the deadlines leave 385–585 ms of queueing slack. Deadline-aware admission therefore rejects
  (fail-closed) almost every request that would have to wait for a refill, and the queue never holds
  more than 2 requests, so ordering has nothing to reorder.
- H3 is falsified.

**RQ3 (trade-offs).**
- The Pareto frontier of the 42 static configurations spans coverage_A by 0.01–0.10, coverage_B by
  0.01–0.09 and G_safe by 0.001–0.005 rps.
- 0 / 37 units have a coverage trade-off of ≥ 0.10 on both tenants, and 0 / 37 a goodput trade-off
  ≥ δ.
- The heterogeneous deadlines (W4x tight 400/600, inverted 1000/500) do not change this.

**Concurrency (H4 confirmed).**
- At C_g ≥ 2 at most 2 checks ever execute together, and C_g = 4 and 8 are identical to 2.
- C_g = 1 binds only in a few units (S −0.006 … +0.030 vs C_g = 2).
- The constraint is the token budget, not execution capacity.

## Table 5 — Static vs adaptive vs oracle (primary; constrained score S, Δ vs optimised static, paired over test traces)

| comparison | range over 37 units (mean Δ S, rps) | units with CI above 0 / below 0 |
|---|---|---|
| best fixed ρ (FCFS-wc) | −0.136 … +0.011 | 0 / 1 |
| Paper 10 ρ = 0.4 | −0.037 … +0.036 | 1 / 3 |
| demand-proportional reservation | −0.052 … +0.028 | 1 / 0 |
| deadline-aware coverage tracker | −0.169 … +0.003 | 1 / 1 |
| clairvoyant schedule (val-fitted, 36 units) | −0.074 … +0.064 | 0 / 1 |
| approximate hindsight oracle (non-causal) | +0.006 … +0.147 | — |
| oracle − hindsight static (dynamic part) | +0.003 … +0.020; noise floor from stationary controls +0.004 | — |
| phase tie sets with empty intersection (ρ truly changes) | 0 / 36 units | — |

The large deltas all come from W4-clusters, W4-contention, W4x-tight and W6-combined. They are not
goodput effects. In those units single test episodes fall just below the 0.15 coverage floor, and
λ = 10 turns a 0.01 shortfall into 0.1 rps of S. Every G_safe difference is ≤ 0.005 rps.

## Table 6 — Calibration sensitivity (primary; range over units)

| variant | opt static feasible | oracle schedule − opt static | best deployable − opt static | clairvoyant − opt static |
|---|---|---|---|---|
| observed-only pool | 37/37 | +0.003 … +0.141 | +0.000 … +0.039 | −0.073 … +0.064 |
| V2 q-conditioned imputation | 37/37 | +0.005 … +0.147 | +0.000 … +0.036 | −0.074 … +0.064 |
| all-NONE / all-BLOCK imputation | 37/37, 37/37 | +0.005 … +0.147 | +0.000 … +0.036 | −0.074 … +0.064 |
| V2 session-mixture service; × 0.917; × 1.063 | 37/37 each | +0.005 … +0.146 | +0.000 … +0.036 | −0.074 … +0.063 |
| API lock on (Paper 10 regime) | 37/37 | +0.006 … +0.147 | +0.000 … +0.036 | −0.074 … +0.064 |
| borrow none (strict partition) | **25/37** | −0.246 … +1.476 | +0.000 … +1.486 | −0.649 … +1.045 |

- Conclusions are invariant to imputation, service-time scaling and the API lock.
- Only the borrow rule matters. With strict partitions, reserved refill is wasted, 12 units become
  infeasible, and the val-selected configuration no longer fits. That is a property of the resource
  rule, not of dynamics.

## Table 7 — PPO GO/NO-GO evidence (pre-registered criteria, primary thresholds)

| criterion | units meeting it (of 37) | note |
|---|---|---|
| C1 structural gain (clairvoyant − opt static ≥ 0.02, CI > 0, Holm) | 0 / 36 | |
| C2 state dependence (empty phase tie-set intersection) | 0 / 36 | |
| C3 beyond noise (oracle − hindsight static ≥ floor + 0.02) | 0 | closest: W7 +0.020 vs threshold 0.024 |
| C4 unmet after heuristics | 1 (W7: oracle − best deployable +0.025 [+0.014, +0.040]) | the oracle is non-causal |
| C5 robust to variants | 1 (W4-clusters, which fails C1–C4) | W7 fails C5 (borrow-none −0.024) |
| C6 zero bypass / budget / concurrency violations | 37 | every C_g, every variant |
| C7 calibrated simulator | ✗ | P1-G2 FAILED |

No unit meets C1–C5, so **NO-GO**.

**Secondary tight thresholds (0.30/0.30, exploratory).**
- W7 meets C3 and C4 (with C5 not evaluated): oracle − opt static +0.29 S.
- 25 units meet C3, but C1 (structural) holds in **none**, and phase-level state dependence (C2) in 5.
- On closer inspection the gains are per-trace *feasibility repair*. Near a binding floor, λ = 10
  magnifies tiny coverage shifts, so the oracle's dynamic part is large even on the stationary
  CTRL-reversed (+0.065; noise floor 0.034). The oracle still satisfies the W7 constraints in only
  40 % of episodes.
- Recorded as a **hypothesis**, not evidence: whether a constraint-tracking controller can beat the
  best static policy when fairness floors sit at the feasibility frontier. That would need a new
  pre-registered version with a constraint-aware (not penalty) objective and episode-level
  satisfaction as the primary metric.

## 7. Calibration (§10 of the brief)

P1-G2 remains FAILED. No new calibration gate was registered in P2.

- **The E4 failure is a verdict-imputation failure, not a latency or mechanics failure.**
  - Blind mode imputes 50 % of E4 always_strong checks and predicts 478 guardrail blocks against 512
    measured, so 34 too few blocks.
  - That inflates G_safe to 0.147 against 0.133 rps (+10.2 %). With only about 16 good requests per
    cell, the measure is fragile.
  - Even the posterior-bound interval [0.134, 0.152] misses the measured value.
  - Observed-verdict replay matches exactly (8/8).
  - Session-scaled service changes P95 (270–313 ms) but not G_safe.
- **Cross-session latency.** Development session P95 is 266–308 ms. The ±6–8 % service scaling moves
  no P2 conclusion (Table 6).
- **Does it affect P2 comparisons?** P2 policies check only required requests, and 8–15 % of their
  checks are imputed (not 50 % as in always_strong). Every comparison is paired on identical imputed
  verdicts, and the all-NONE / all-BLOCK extremes leave every conclusion unchanged.
- **Regimes outside calibrated data.**
  - The no-lock concurrency regime (Paper 10 always had the API lock). The lock variant gives the
    same results.
  - ρ = 1.0, provider faults, and the decoupled slot semantics themselves.

No real-system validity is claimed.

## 8. RQ answers and decision

| RQ | answer | class |
|---|---|---|
| RQ1 | **Yes.** Decoupling removes the monopoly: coverage_A 0 → 0.15–0.53 at ρ = 0.8; slots are physical and shared. | simulator_estimate + tests |
| RQ2 | **No meaningful improvement** at B_g = 0.4. Disciplines only redistribute coverage between tenants; deadline-aware admission keeps queues ≤ 2 deep. | simulator_estimate; mechanism inferred |
| RQ3 | **No.** The trade-off surface is nearly flat (≤ 0.10 coverage, ≤ 0.005 rps goodput); the binding resource is the token budget. | simulator_estimate |
| RQ4 | **No.** No deployable or clairvoyant policy beats the optimised static on S beyond noise. The oracle's dynamic part (≤ 0.020) sits within δ of the stationary noise floor. | simulator_estimate |
| RQ5 | **NO-GO.** Not sufficiently sequential or state-dependent; and the simulator is not calibrated. | inferred |

**Decision: RL NO-GO** for the P2 formulation. Strong non-learning baselines match the dynamic upper
bound, and the problem is budget-bound rather than scheduling-bound.

What could change the answer, each requiring a new pre-registered version:
1. Budget regimes where demand ≈ B_g (only 4 of 153 test phases were below budget), so allocation
   decisions are marginal rather than saturated.
2. Longer safety-stage deadlines, or explicit deferral, so that queues and ordering actually form.
3. A constraint-aware objective with fairness floors at the feasibility frontier (the secondary
   hypothesis).
4. A passing calibration in those regimes.

## 9. Limitations

- Exploratory simulator evidence only. P1-G2 is FAILED, and the decoupled and no-lock regimes are
  extrapolations.
- The oracle is a local search (a lower bound on the hindsight optimum), with 20 s epochs and ρ-only
  actions at a fixed discipline.
- S is a penalty form (λ = 10). Near binding floors it amplifies noise; feasibility is reported
  separately for that reason.
- Global thresholds are slack in easy scenarios.
- Workloads are the P1.5 synthetic suite; no new conditions were added.
- Two tenants; safety-stage latency only.
- **Deviations from protocol.** None after registration. Before registration, the `--dry` checks led
  to the secondary tight threshold set (once the primary rule was seen to be slack on dry-run val
  data) and to fixing analysis key bugs.

## 10. Provenance and reproduction

- **Commits (local, not pushed):**
  - `4d60b50`: G0/G1 code, tests and protocol.
  - `e019257`: frozen val selection; test results produced here.
  - The commit adding this report and results.
- **Source data:** the Paper 10 source repository is unmodified.
- **Environment:** CPU only. No AWS, Bedrock, GPU or service actions.
- **Wall time:** val 8.7 min; test 12.5 min (77,860 episodes + 760 oracle searches + 57,960
  sensitivity episodes, 8 workers); analysis 13 s.

```
.venv/bin/python -m pytest                       # 202 tests
.venv/bin/python scripts/run_p2.py --stage val     --out <sel>
.venv/bin/python scripts/run_p2.py --stage test    --selection results/p2/selection --out <test>   # needs committed selection, clean tree
.venv/bin/python scripts/run_p2.py --stage analyze --selection results/p2/selection --test results/p2/test --out <an>
```

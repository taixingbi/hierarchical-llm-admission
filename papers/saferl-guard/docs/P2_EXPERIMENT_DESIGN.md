# P2 experiment design

Pre-registered analysis rules: `docs/P2_PROTOCOL.md`. Problem definition: `docs/P2_PROBLEM_FORMULATION.md`.

## Workloads

The P1.5 suite is reused unchanged: catalog v1, 2 controls + W1–W6 (34 scenarios) + W7 (random instances,
with held-out patterns on test). It keeps the same seeds (train 3100–3107, val 1100–1109, test 2100–2109,
W7 test 2100–2119), the same family-split prompt pools and the same frozen q, so the traces are
byte-identical to P1.5's (test manifests: `results/p1_5/test/manifests_test.json`). No new workload
conditions are added. Decoupling is tested through the resource configuration (C_g, borrow rule, lock),
not through new traffic.

Phases are tagged into categories from the manifests:
- A-dominant: B's share of required demand < 0.4.
- B-dominant: B's share > 0.6.
- Contending: share in 0.4–0.6 with demand > B_g.
- Single tenant active: one tenant has < 5 % of arrivals.
- Demand below budget: required rps < B_g(t).
- Demand far above budget: required rps > 2·B_g(t).

## Policy space and baselines (same budget, C_g, tenant policies, admission rules and shield for all)

Static configurations: ρ ∈ {0, .2, .4, .6, .8, 1.0} × discipline ∈ {FCFS, FCFS-wc, strict priority,
EDF, weighted fair w_B ∈ {.3, .5, .7}} = 42.

| # | baseline | definition | selected on |
|---|---|---|---|
| 1 | Paper 10 fixed ρ = 0.4 | Paper10Proposed (reject mode), decoupled resources | — |
| 2 | best fixed ρ | FCFS-wc, ρ chosen by the P2 rule | val, per scenario |
| 3 | FCFS | strict FCFS, ρ by the P2 rule | val |
| 4 | strict priority | B first, ρ by the P2 rule | val |
| 5 | EDF | ρ by the P2 rule | val |
| 6 | weighted fair | (w_B, ρ) by the P2 rule | val |
| 7 | demand-proportional reservation | P1.5 `DemandHeuristic` (α, h), FCFS-wc | val (global) |
| 8 | deadline-aware tracker | `CoverageTracker` + EDF: raise ρ when B's running coverage < c_B + m, lower when A's < c_A + m (m, step) | val (global) |
| 9 | optimised static (fairness-constrained) | best of all 42 configurations by the P2 rule | val, per scenario |
| 10 | approximate hindsight oracle (**non-causal**) | per test trace; ρ schedule over 20 s epochs at the scenario's optimised-static discipline; coordinate ascent on S from the best constant ρ for that trace | — |
| + | clairvoyant schedule (non-deployable) | one schedule per scenario fitted on the 10 val traces, scored on test | val |

The "P2 rule" is: maximise mean val G_safe among configurations meeting both thresholds in the val
mean; otherwise use the conservative fallback.

## Resource configurations

- Primary: decoupled, C_g = 2, no lock, idle-borrow.
- Concurrency sweep: C_g ∈ {1, 4, 8}. Static grid plus baselines 1, 7, 8 and 9, with the optimised
  static re-selected on val per C_g and thresholds as frozen for C_g = 2.
- RQ1 reference: the V1 resource model, fixed ρ ∈ {0, …, 0.8} with FCFS-wc, on the same traces.
  These must reproduce P1.5's test values exactly.

## Analyses

1. Resource validation (Table 1): every episode has max simultaneous executions ≤ C_g and zero
   bypass, budget and concurrency violations; RQ1 coverage comparison; P1.5 reproduction through the
   P2 code path.
2. Fairness feasibility (Table 2): feasible static configurations per scenario (val and test), whether
   the optimised static is feasible, per-episode satisfaction, fallback use.
3. Per-tenant coverage (Table 3) and goodput/deadlines/latency/utilisation (Table 4). RQ2 discipline
   comparison. RQ3 Pareto frontier.
4. Static vs adaptive vs oracle on S (Table 5). Phase landscape on S. Noise floor from the
   stationary controls.
5. Calibration sensitivity (Table 6): observed-only pool, V2 q-conditioned imputation, all-NONE,
   all-BLOCK, V2 session-mixture service, service × 0.917 / × 1.063 (fastest / slowest development
   session P95), API lock on, borrow none.
6. GO/NO-GO evidence (Table 7).

The tight threshold set (secondary, pre-registered) repeats analyses 2, 3 (coverage) and 4. Its purpose
is to test whether binding constraints create a dynamic opportunity. It cannot by itself produce a GO.

## Threats

- The simulator is uncalibrated (P1-G2 FAILED). The no-lock concurrency regime is outside Paper 10's
  data.
- Global thresholds are slack in easy scenarios and tight in hard ones.
- The oracle is a local search, i.e. a lower bound on the hindsight optimum.
- Penalty-based S makes "feasibility first" explicit but is not a true constrained optimiser.

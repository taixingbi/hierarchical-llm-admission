# P2 research questions (pre-registered 2026-12-04)

P2 is a problem-reformulation and feasibility study. It is versioned separately from P1/P1.5, whose
results, objective (`J_v1 = G_safe + coverage_B`), action space and gates stay frozen. **No PPO or other
RL policy is trained in P2.** All P2 evidence is `simulator_estimate` (exploratory while P1-G2 is FAILED)
unless marked `measured`.

| id | question | how it is answered (docs/P2_PROTOCOL.md) | evidence class |
|---|---|---|---|
| RQ1 | Does separating guardrail invocation budget from inflight concurrency eliminate the ρ = 0.8 monopoly? | same traces, same ρ, V1 resource model vs decoupled model: coverage_A and coverage_B at each ρ; property tests that ρ cannot change slots | simulator_estimate + tests |
| RQ2 | Can a queue scheduler improve deadline success and fairness at a fixed strong-check budget? | FCFS, FCFS work-conserving, strict priority, EDF, weighted fair, each at its val-selected ρ, same budget and C_g: deadline-miss rate, per-tenant coverage, Jain | simulator_estimate |
| RQ3 | Do heterogeneous tenant policies and deadlines create meaningful trade-offs between Safe SLO-Goodput, coverage and fairness? | Pareto frontier of 42 static configurations on (G_safe, coverage_A, coverage_B); fairness-constraint feasibility per scenario | simulator_estimate |
| RQ4 | Does dynamic scheduling beat optimised non-learning baselines? | constrained score S: optimised static vs adaptive heuristics vs val-fitted clairvoyant schedule vs approximate hindsight oracle, paired on matched test traces | simulator_estimate |
| RQ5 | Is the reformulated problem sequential and state-dependent enough to justify RL? | pre-registered criteria C1–C7 → GO / NO-GO | inferred |

Hypotheses (stated before any P2 evaluation; each may be falsified):

- H1 (RQ1): with decoupled slots, coverage_A > 0 at every ρ, including 0.8 and 1.0.
- H2 (RQ1/RQ4): once slots no longer encode the reservation, ρ has a much smaller effect on coverage,
  because unused reserved refill may be borrowed. A large static/dynamic gap is not expected.
- H3 (RQ2): deadline-aware ordering (EDF) lowers deadline misses relative to FCFS under bursts.
  Under token-bound load, ordering changes *who* is served more than *how many*.
- H4 (RQ3): concurrency (C_g ≥ 2) rarely binds at B_g = 0.4 with ~190 ms service, so C_g ∈ {2, 4, 8}
  give similar results; C_g = 1 may bind during bursts and latency surges.

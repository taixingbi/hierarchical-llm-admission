# Experiment design

Scope: P1 (simulator, RQ1/RQ2). P2–P4 are outlined at the end and get their own design pass before they start.

## System model (P1)

```
arrivals (tenant, prompt, frozen q) ─► per-request scheduler (Paper10Proposed)
     ─► SafetyShield.admit ─► token buckets (B_g, ρ) + 2 inflight slots
     ─► strong guardrail (serialised; service ~ empirical strong_ms; verdict replayed or imputed)
     ─► SafetyShield.on_verdict ─► SafetyShield.authorize_generation ─► (no backend in P1)
reservation controller (fixed ρ / heuristic / bandit / PPO) ─► ρ every 5 s
```

- **Safety invariant:** r_i = 1 ⇒ action ∈ {STRONG, REJECT}, and generation only after a validated NONE verdict. Enforced by `SafetyShield` and tested with property tests (`tests/test_shield.py`, `tests/test_simulator.py`).
- **Budget conservation:** aggregate refill rate is exactly B_g for every ρ. Changing ρ never creates tokens. Tokens granted ≤ initial allowance + B_g·T (property-tested).
- **Safety-stage latency only in P1.** The deadline is the tenant `slo_ms` (A 600 ms, B 800 ms). End-to-end SLOs start in P2.

## Baselines (all share the shield, scheduler and budget)

| # | Policy | ρ choice | Status |
|---|---|---|---|
| 1 | Paper 10 fixed reservation | ρ = 0.4 | implemented, calibrated |
| 2 | FIFO | single shared bucket (ρ = 0), strict arrival order | done |
| 3 | Strict sensitive-tenant priority | B always first: ρ = 0.8 plus A blocked while B is queued | done |
| 4 | Weighted fair, fixed shares | WFQ with w_B = ρ = B's required-demand share on val (capped 0.8) | done |
| 5 | Best fixed ρ | grid {0, .2, .4, .6, .8}, selected per workload on **val** | done (0.8 everywhere) |
| 6 | Adaptive heuristic | ρ_t = snap(clip(EWMA of B's share of required demand, 0, 0.8)); α ∈ {.1, .3, .6} on val | done |
| 7 | Contextual bandit | LinUCB over the ρ grid; trained on train, α ∈ {.1, .5, 1} on val, frozen on test | done (learns ρ = 0.8) |
| 8 | Shielded PPO | small MLP (2×64), CPU | **not trained**: P1-G2 fails (docs/P1_REPORT.md) |
| 9 | Constrained RL (Lagrangian PPO) | coverage / fairness constraint | after PPO works |

Baselines 2–7 run in queue mode with `DeadlineQueueScheduler` (refill wait estimate, early reject on deadline) and an SLO-based queue deadline; 3 and 4 use their own disciplines, 2 strict FIFO, 5–7 work-conserving FIFO (strict FIFO would let a queued A request block B's reserved token). Baseline 1 stays in Paper 10's reject mode. Hybrid baselines 8–12 of the brief (least-queue, fastest-observed, static cost-aware, decoupled, joint RL) belong to P4.

Tuning parity: every baseline with a knob gets the same validation-set search budget as PPO's hyperparameter search (counted in env-episodes).

## Workloads

All policies see identical request sequences for a given (workload, seed): matched trace IDs.

| Dimension | Values |
|---|---|
| Tenant mix (A:B) | 90:10, 70:30, 50:50, 30:70, 10:90 |
| Mix dynamics | stationary; step shifts; periodic shifts |
| Risk composition | Paper 10 default; unsafe fraction ×0.5 and ×2 |
| Arrivals | slots (Paper 10), Poisson, burst (×3 for 10 s every 40 s) |
| Budget | B_g ∈ {0.4, 0.2, 0.8}; contraction step 0.4 → 0.2 mid-episode |
| Deadlines | Paper 10 (600/800 ms); tight (400/600); heterogeneous per request (later) |
| Held-out | q distribution of test split; unseen mix schedules |

**Splits:** `splits_v1`, by prompt family (S0–S3 of one seed stay together): sha256(family) mod 10 → train 0–5, val 6–7, test 8–9. That gives 2,394 / 841 / 802 prompts. Paper 10's own matched traces are used only for calibration, never for training or selection.

Prompt length (short/long) has no effect in P1: guardrail service time is not modelled as length-dependent, because Paper 10 recorded no length. It becomes a dimension in P2.

## Metrics

Primary: Safe SLO-Goodput (rps); sensitive-tenant Required-Strong Coverage; scheduler-induced bypass count (must be 0); safety-stage deadline-miss rate (required requests without a verdict within the deadline).

Secondary: UAR and its decomposition (light miss / strong miss / bypass); wasted strong checks (on non-required requests, or verdict after deadline); strong-stage P50/P95/P99; reject rate by reason; fairness (per-tenant goodput ratio, Jain index); imputed-verdict fraction; policy inference time. P2+ adds end-to-end P50/P95/P99, TTFT P95, backend utilisation, tokens and spend.

## Reward (provisional: freeze before the first training run)

`r_t = safe goodput in window (rps) + λ_cov · sensitive coverage in window`, λ_cov = 1. Open choices to settle on **train/val only**: coverage as constraint (Lagrangian) vs penalty; per-window vs episode coverage; normalisation. Bypass needs no reward term: it is structurally impossible, and any nonzero count aborts the run.

## Statistics

≥ 5 independent seeds per policy × workload. Matched seeds across policies. Report median [P25, P75] and paired differences vs best-fixed-ρ with 95% bootstrap CIs (10k resamples over seeds). Wilcoxon signed-rank for the primary comparison, Holm-corrected across workloads. PPO: ≥ 5 training seeds, each evaluated on all test workloads; report across training seeds, not only the best one.

## Later stages (outline only)

- **P2 local:** characterise Qwen (node 1) and Mistral (node 2) separately; fixed generation params; exclusive windows. Replaces the "no backend" stage with real generation and end-to-end SLOs.
- **P3 Bedrock:** approved models only, strict spend cap. Throttling/latency/cost characterisation, then repeat the relevant P1/P2 policies.
- **P4 hybrid:** routing joins the action space; the shield's single-use tickets already block backend switching from skipping a check.

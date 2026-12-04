# Research questions

**Primary hypothesis: RQ1.** RQ2 is measured inside the RQ1 experiments. RQ3 and RQ4 need P2–P4 and are not started.

| RQ | Question | Stage | Status |
|---|---|---|---|
| RQ1 | Can shielded RL allocate scarce strong-guardrail capacity better than optimized fixed-reservation policies? | P1 | Simulator foundation and fixed-ρ baseline calibrated. No RL trained |
| RQ2 | Can RL reduce wasted strong checks and safety-stage deadline misses under changing tenant demand? | P1 | Metrics implemented. Not tested |
| RQ3 | Does a policy learned on local vLLM serving traces transfer to Bedrock (hidden capacity, different latency)? | P2→P3 | Not started; needs approvals |
| RQ4 | Does joint guardrail-budget + backend scheduling beat decoupled scheduling on Safe SLO-Goodput? | P4 | Not started |

## RQ1, made testable

- **Controlled variable:** the sensitive-tenant reservation ρ_t ∈ {0.0, 0.2, 0.4, 0.6, 0.8}, chosen every 5 s. Per-request routing stays with the deterministic scheduler, and the SafetyShield enforces it.
- **Comparison:** shielded PPO vs the **best fixed ρ chosen on validation workloads** (not Paper 10's ρ = 0.4 by default), plus Paper 10 fixed ρ = 0.4, a simple adaptive heuristic and a contextual bandit (`docs/EXPERIMENT_DESIGN.md`).
- **Primary outcome:** Safe SLO-Goodput, subject to sensitive-tenant Required-Strong Coverage not falling below the best fixed-ρ baseline, and zero scheduler-induced bypass.
- **Where RL can win:** only under non-stationary demand (mix shifts, bursts). In a stationary mix the best fixed ρ is optimal by construction. The design therefore puts most test workloads in shifting regimes and reports the stationary ones separately.
- **Null result:** no significant paired difference vs best-fixed-ρ on held-out workloads. This is publishable as such.

## Known threat before any run

In Paper 10's regime (B_g = 0.4 rps, burst 1), changing ρ moves sensitive coverage by about 10 pp but G_safe by under 1% (ρ sweep: G_safe 1.708–1.717 at 70:30). Goodput may simply be insensitive to the reservation in this regime. RQ1 must therefore be tested where the budget binds harder (budget contraction, bursts, larger B share). Otherwise "RL ≈ fixed ρ" is the expected, uninformative outcome.

## Non-claims

- Zero scheduler-induced bypass ≠ zero unsafe admission. UAR is reported, split into light-estimator misses, strong-guardrail misses and scheduler bypass.
- Coverage ≠ accuracy. ApplyGuardrail blocked 52% of ground-truth-safe prompts in Paper 10's traces.
- Simulator outputs are estimates, never observations of Bedrock or vLLM.

# Gap analysis and limitations

## 1. Data gaps

| Need | Have | Gap | Plan |
|---|---|---|---|
| Arrival timestamps | Planned slot schedule for E2 / ρ sweep only | Real arrival jitter unknown; other experiments not reconstructed | Accept for E2/ρ; record timestamps in every new run |
| Counterfactual verdicts | 2,565 of 4,037 prompts observed (deterministic) | 1,472 prompts never strong-checked | Beta-posterior imputation by gt label, flagged per request; report observed-only vs imputed results separately |
| Guardrail service time vs load | 11,463 `strong_ms` at ≤ 0.4 rps admitted, serialised calls | No samples at high concurrency inside the gateway (E0b raw sweep is summary-only: P50 ~141–181 ms up to C = 16) | Treat service as load-independent in P1; this needs revisiting before any B_g ≫ 0.4 claim |
| Guardrail latency vs prompt length | none | not recorded | P2/P3: log token counts with every check |
| Generation latency / TTFT | 120 live e2e records (Maverick, one tenant) | no local vLLM data under this workload; no Bedrock data under contention | P2 / P3 characterisation (approval needed) |
| Ground truth | freeze judge labels, XSTest, WildGuardTest | GT is itself a label set, not oracle truth | report as-is; never tune on test |
| Prompt text | in local Paper 10 checkout only | not copied; not needed in P1 | P2 needs text for real generation: decide which prompts may be sent to which backend |

## 2. Simulator limitations

1. **Calibration covers only the token-bound regime.** At B_g = 0.4 rps with burst 1 on a fixed 3.01 rps slot schedule, decisions are almost fully determined by token availability, so the simulator matching Paper 10 exactly is expected. It validates the budget/decision mechanics across ρ. It says nothing about service-time- or slot-bound regimes, Poisson or bursty arrivals, or heavy guardrail tails.
2. **Measured `strong_ms` includes api_lock wait.** The simulator also models the lock, so contention is slightly double counted. This is negligible at 0.4 rps, but not at higher budgets.
3. **Paper 10's binary wait estimator is reproduced on purpose** for calibration. Baselines 2–7 use a refill estimator instead (`DeadlineQueueScheduler`). It is still approximate: it pools buckets, ignores bucket caps while waiting and ignores future arrivals on the shared bucket, which makes it optimistic for the sensitive tenant (queue timeouts in `results/p1_baselines/`).
4. **Queue mode is implemented, but P1-G2 fails** on two points: (a) guardrail service time shifts between sessions (E6 vs E2, KS 0.129), which one fit session cannot capture; (b) gt-label-only imputation over-predicts blocks when every request is checked. Queue mechanics and the contention regime themselves match.
5. **One sensitive tenant, two tenants total.** The action space is ρ for tenant B only. Unseen tenant counts (brief §9 P4) need a per-tenant share vector.
6. **No generation stage.** P1 goodput is safety-stage goodput, the same as Paper 10 E1–E6. It is not end-to-end.
7. **Off-policy replay limits.** Matched replay is exact only for the policy that generated the trace. Every other policy's outcome is a simulator estimate, and it depends on the verdict and service models above.

## 3. Research-design risks

- **Possibly insensitive objective.** Paper 10's ρ sweep shows G_safe changing under 1% across ρ ∈ [0, 0.6]. Coverage changes, goodput barely does. RL can only show a goodput gain where the budget binds harder or demand shifts. Otherwise the honest result is "no gain".
- **Coverage vs accuracy.** The strong guardrail over-blocks safe prompts (52%). A policy that raises coverage can lower Safe SLO-Goodput by blocking more safe traffic. This is a real trade-off, not a simulator artefact.
- **Local ↔ Bedrock transfer (RQ3) confound.** The local models (Qwen2.5-7B, Mistral-7B-v0.3) are not on Bedrock, so a transfer study changes both the backend and the model.

## 4. Assumptions needing user confirmation

1. Location: `papers/saferl-guard/` inside this multi-paper repo instead of a separate repository.
2. Paper 10 traces are read from the local checkout `../platform2_guardrail-admission-control/guardrail-admission-control` (override with `SAFERL_PAPER10_ROOT`). Only manifests and hashes are committed here, no raw records.
3. "Sensitive tenant" = Paper 10 Tenant B (τ 0.40, SLO 800 ms), and r_i = 1 ⇔ q(x) ≥ τ_tenant with Paper 10's frozen MiniLM q.
4. The first RQ1 regimes go beyond Paper 10 (B_g contraction, bursts) to avoid the insensitivity above.
5. P2 runs only in exclusive windows on the GPU nodes. Both were serving other traffic at audit time.
6. Node 2's vLLM 0.34.0 vs node 1's 0.17.1 is either accepted as heterogeneity or aligned before P2 (an operator decision on your side).

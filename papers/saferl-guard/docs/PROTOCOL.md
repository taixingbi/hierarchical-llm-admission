# Protocol

## Stage gates

A stage starts only after every gate of the previous stage passes. Gate results are committed with provenance.

| Gate | Check | Status (2026-12-03) |
|---|---|---|
| P0-G1 | Three source repos audited from code; deployed versions recorded | pass (`docs/REPO_AUDIT.md`, `results/p0_audit/backends.json`) |
| P0-G2 | SafetyShield unit + property tests pass (no bypass under arbitrary actions and guardrail faults; budget conservation) | pass (`tests/test_shield.py`, `tests/test_budget.py`) |
| P0-G3 | Paper 10 import: valid commit, stale archive refused, schema validated, metrics reproduce Paper 10 published tables exactly | pass (`tests/test_calibration_smoke.py`) |
| P1-G1 | Simulator calibration on held-out Paper 10 cells: \|ΔG_safe\|/G_safe ≤ 5%, \|Δcoverage_B\| ≤ 5 pp, \|Δstrong P50\|/P50 ≤ 10%, bypass = 0, in both verdict modes | pass in the token-bound regime only (`results/p1_calibration/`) |
| P1-G2 | Queue-mode baselines (FIFO, strict priority, weighted fair) calibrated against Paper 10 always_strong / load_aware cells | not started |
| P1-G3 | Baselines 1–7 run on val workloads, best fixed ρ selected, ≥ 5 seeds | not started |
| P1-G4 | Reward frozen in this file before the first PPO run | not started |
| P2 entry | User approval for local load windows (see below) | **needs approval** |
| P3 entry | User approval for paid Bedrock calls and a spend cap | **needs approval** |

### P1-G2 thresholds (fixed 2026-12-03, before the first queue-mode calibration run)

Matched replay of Paper 10 cells the fit never saw: E2 always_strong / load_aware / risk_only
(4 mixes × 5 reps) and all four E6 ablations (5 reps; E3 overload arrivals, recorded `t_s`).
E6 `no_early_reject` (queue mode, 2 s timeout, P95 = timeout) is the **contention / latency-
sensitive** regime. Service samples come only from the P1-G1 fit cells (E2 proposed). Per
config, medians over reps (sim = mean over 10 seeds per rep), both verdict modes:

| metric | threshold |
|---|---|
| G_safe | \|Δ\|/meas ≤ 5% |
| strong checks | \|Δ\|/meas ≤ 10% |
| checked within SLO | \|Δ\|/meas ≤ 15% |
| strong P95 (arrival → verdict, incl. queue wait) | \|Δ\|/meas ≤ 15% |
| queue timeouts | \|Δ\| ≤ max(3, 20% of meas) |
| scheduler bypass | 0 |

The shield's "required" threshold follows each Paper 10 policy's own τ (tenant τ for proposed
with use_tenant, else the global 0.5), so calibration tests mechanics, not a stricter definition.

P1-G1 does not validate service-time- or contention-bound regimes. Before claiming any RL result in such a regime, add a validation point there (see `docs/GAP_ANALYSIS.md` §2).

## Actions requiring explicit user approval

- Any request that is not a read-only GET to `10.10.10.1/2` (generation, benchmarks, `/reset_prefix_cache`), and any SSH, restart, install or config change on the GPU nodes.
- Any Bedrock call, including `check_models.py`, `ListFoundationModels`, ApplyGuardrail, and Service Quotas reads that need credentials. Also any quota-increase request.
- Any change to the three source repositories, including the local Paper 10 checkout.

## Provenance (every result directory)

`provenance` block with code commit and dirty flag, config key, Python/numpy/gymnasium versions, platform, Paper 10 commit and match flag, manifest sha256, seeds, and `evidence_class`. Result directories are never overwritten: scripts refuse an existing non-empty `--out`. Configs cited by a result are immutable: copy to a new key instead of editing.

## Evidence classes

Every number in a doc, table or paper draft is tagged with one of these:

| Class | Meaning | Example today |
|---|---|---|
| measured | Observed on a real system | Paper 10 traces; `backends.json` snapshot |
| simulator_estimate | Produced by the simulator | `results/p1_calibration/` sim columns |
| inferred | Derived by reasoning from the above | "goodput is insensitive to ρ at B_g = 0.4" |
| hypothesis | Not yet tested | RQ1–RQ4 |

## Current evidence ledger

| Statement | Class | Source |
|---|---|---|
| ApplyGuardrail verdicts were deterministic per prompt (2,565 prompts, 0 conflicts) | measured | Paper 10 traces, `data/manifests/paper10_e2_rho_v1.json` |
| ApplyGuardrail blocked 52% of gt-safe and allowed 5.9% of gt-unsafe prompts | measured | same |
| Simulator reproduces Paper 10 fixed-ρ counts on held-out ρ cells | simulator_estimate vs measured | `results/p1_calibration/calibration.md` |
| Reservation ρ moves sensitive coverage about 10 pp but G_safe under 1% at B_g = 0.4 | measured (Paper 10 ρ sweep) / inferred | Paper 10 `results/sweep_rho` |
| Shielded RL beats best fixed ρ | hypothesis | — |

## Failure-mode test matrix

| Failure | Where tested | Status |
|---|---|---|
| Missing verdict, malformed response, unknown verdict | `test_shield.py`, `test_simulator.py` | covered |
| Guardrail timeout | same (fault injection) | covered |
| Guardrail API exception (incl. permission / throttle surfaced as error) | same (`p_guardrail_error`) | covered as generic error; AWS-specific mapping comes with the P3 adapter |
| Invalid RL / scheduler action | `test_shield.py`, adversarial scheduler in `test_simulator.py` | covered |
| Budget exhaustion, token oversubscription | `test_budget.py` property, `test_simulator.py` | covered |
| Backend switching to skip a check (ticket reuse, forged ticket) | `test_shield.py` | covered at shield level; no real backends yet |
| Unknown tenant | both | covered |
| Provider throttling, local GPU outage, health changes, stale queue depth, model mismatch | — | P2/P3 (needs backend adapters) |
| Tenant starvation | — | metric to add with queue mode (P1-G2) |

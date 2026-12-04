# P1 report: queue mode, baselines 1–7, calibration (2026-12-03)

**Bottom line.** Queue mode and baselines 1–7 are implemented and run. The shield held in every run: zero scheduler-induced bypass and budget conservation, across 700 test episodes and all property tests. **Shielded PPO was not trained.** The queue/contention calibration gate P1-G2 fails as pre-registered, and the baseline results leave little room for a learned ρ controller under the frozen objective: a constant ρ = 0.8 is already the best policy on validation in every workload. No RL claim is made.

Every number below is a **simulator_estimate** unless marked **measured** (Paper 10 traces).

## 1. Stage gates

| Gate | Result | Evidence |
|---|---|---|
| P1-G1 fixed-ρ calibration (token-bound) | pass (unchanged) | `results/p1_calibration/` |
| P1-G2 queue-mode + contention calibration | **FAIL** (observed 13/16 configs, blind 9/16) | `results/p1_queue_calibration/` |
| P1-G3 baselines 1–7 on val, best ρ selected, ≥ 5 seeds | pass | `results/p1_baselines/` |
| P1-G4 reward frozen before training | pass (PROTOCOL.md §Reward) | — |
| PPO entry (all of G1–G4) | **not met** → PPO not trained | — |

## 2. Tests

131 tests pass (`.venv/bin/python -m pytest`), 63 of them new in this stage:

| file | tests | covers |
|---|---|---|
| test_shield_queue.py (new) | 10 | QUEUED state, dequeue/expire, defer; budget `set_rate`, `time_to_token`; 300-example property test: no bypass, conservation, no expired-and-granted request |
| test_queue_sim.py (new) | 46 | 5 disciplines × 3 arrival processes × faults: no bypass, conservation, queue bounded; FIFO order; strict priority; WFQ weights; work-conserving FIFO; fixed/SLO queue deadlines; queue_full; rate contraction; common random numbers; Paper 10 policy replica = P1-G1 scheduler |
| test_baselines.py (new) | 7 | exact Wilcoxon, Holm, bootstrap; EWMA, LinUCB learn/freeze; runner invariants; matched traces |
| existing (shield, budget, simulator, adapter, calibration smoke) | 68 | unchanged, plus the Paper 10 provenance check (now: camera-ready commit is an ancestor and trace sha256s match) |

## 3. Calibration (P1-G2)

Matched replay of 16 held-out Paper 10 configs (E2 always_strong / load_aware / risk_only × 4 mixes; E6 four ablations; 5 reps each; 10 sim seeds per rep). Thresholds were fixed in PROTOCOL.md before the first run.

| config | G_safe err | checks | in-SLO | queue t/o | strong P95 err | pass (obs / blind) |
|---|---|---|---|---|---|---|
| E2 always_strong (4 mixes) | 0.0% | exact | exact | 0 / 0 | −7% … +12% | ✓ / ✗ (blind G_safe −47% … −65%) |
| E2 load_aware (4 mixes) | 0.0% | exact | exact | 0 / 0 | −2% … +9% | ✓ / ✓ |
| E2 risk_only (4 mixes) | 0.0% | exact | exact | 0 / 0 | +4% … +10% | ✓ / ✓ |
| E6 full / no_deadline / no_tenant | 0.0% | exact | exact | 0 / 0 | **+15% … +18%** | ✗ / ✗ |
| **E6 no_early_reject (contention regime)** | 0.0% | 39 / 39 | 16 / 16.5 | 25 / 25 | +0.2% (2023 vs 2028 ms) | ✓ / ✓ |

Diagnosis (measured):
- **Service-time session shift.** In the E6 run, ApplyGuardrail was faster: P50/P95/P99 184/266/325 ms against 192/303/421 ms in the E2 fit session (KS 0.129). The other E2 cells match the fit (KS 0.020). One fit session cannot estimate session-to-session variation.
- **Blind imputation bias under always-strong.** Imputing by gt label alone predicts 768 blocks against 609 measured. With every request checked, G_safe is about 0.1 rps and very sensitive to that.

What passed matters for the baselines: the queue mechanics (polling, timeouts, queue_full, deadline rejects, token/slot accounting) reproduce every count in all 16 configs, including the contention regime. What failed is tail service latency across sessions, and imputation when every request is checked.

## 4. Baselines (test split, 10 matched seeds)

Five workloads: Paper 10 slot schedule; bursts (×3, 10 s every 40 s); tenant-mix steps (90→30→70 % A); bursts plus B_g contraction 0.4 → 0.2 at 60 s; bursts with tight deadlines (400/600 ms). Selection on val (5 seeds); reference = best fixed ρ selected on val **per workload**. Full tables: `results/p1_baselines/baselines.md`.

Median J = G_safe + coverage_B, observed-verdict pool (no imputation):

| policy | paper10_slots | bursty | mix_shift | contraction | tight_deadline |
|---|---|---|---|---|---|
| 1 Paper 10 ρ = 0.4 (reject mode) | 2.180 | 2.872 | 1.894 | 2.812 | 2.406 |
| 2 FIFO (ρ = 0) | 2.158 | 2.850 | 1.867 | 2.761 | 2.391 |
| 3 strict priority B (ρ = 0.8) | 2.255 | 2.954 | 1.938 | 2.874 | 2.431 |
| 4 weighted fair (w_B = ρ = B demand share) | 2.222 | 2.908 | 1.944 | 2.849 | 2.431 |
| 5 best fixed ρ (val: 0.8 everywhere) | 2.255 | 2.955 | 1.933 | 2.875 | 2.431 |
| 6 adaptive EWMA (α = 0.6) | 2.237 | 2.925 | 1.899 | 2.845 | 2.429 |
| 7 LinUCB (α = 0.1, frozen) | 2.255 | 2.955 | 1.933 | 2.875 | 2.431 |

Paired differences vs best fixed ρ (mean over seeds, 95% bootstrap CI, exact Wilcoxon, Holm over 5 workloads). Counts are workloads with Holm p < 0.05 where the policy is worse / better.

| policy | J worse/better | Safe SLO-Goodput worse/better (range of Δ, rps) | coverage_B worse/better (range of Δ) |
|---|---|---|---|
| 1 Paper 10 ρ = 0.4 | 5 / 0 | 0 / 0 (−0.002 … +0.003) | 5 / 0 (−0.090 … −0.028) |
| 2 FIFO | 5 / 0 | 0 / 0 (−0.008 … −0.002) | 5 / 0 (−0.097 … −0.035) |
| 3 strict priority | 0 / 0 | 0 / 0 (0.000 … +0.002) | 0 / 0 |
| 4 weighted fair | 3 / 0 | 0 / 0 (−0.005 … 0.000) | 3 / 0 (−0.042 … +0.006) |
| 6 adaptive EWMA | 4 / 0 | 0 / 0 (−0.006 … +0.002) | 4 / 0 (−0.035 … −0.004) |
| 7 LinUCB | 0 / 0 | identical decisions (learned ρ = 0.8 always) | identical |

The full (imputed-verdict) pool gives the same pattern (adaptive EWMA: 5/0 on coverage). Its imputed-verdict share is 5–13% of checks.

Other required metrics, from `baselines.md`:
- **UAR.** About 0.20–0.33 on the observed pool and is dominated by **light misses** (unsafe prompts with q below τ: 0.30 of 0.32 on paper10_slots). No scheduler can change that component. Bypass component: 0 everywhere.
- **Deadline misses.** Very high in every policy: required demand exceeds B_g in every workload, as intended for the token-bound regime. Lower ρ sometimes reduces them (mix_shift: −5.8 per episode with Paper 10 ρ = 0.4), because tenant A's required requests then get more tokens.
- **Queue timeouts.** 20–50 per episode for queueing policies with a reservation (ρ > 0), none for FIFO at ρ = 0. They are mostly Tenant B requests: B's refill estimate pools its reserved bucket with the shared bucket, but Tenant A requests arriving later also draw from the shared bucket, so the estimate is optimistic. These count as deadline misses, never as bypass.
- **Wasted strong checks.** 0–2 per episode.
- **Fairness.** Jain index 0.82–0.86 with little spread across policies; B/A normalised goodput ratio 0.37–0.42.
- **Policy overhead.** About 1–2 µs per request decision. Controllers: about 0.1 µs (fixed), about 1 µs (EWMA), about 26 µs (LinUCB).

## 5. Interpretation

1. **Safe SLO-Goodput is insensitive to the reservation policy** in every workload (no significant difference, |Δ| ≤ 0.008 rps, under 0.5%). This reproduces Paper 10's ρ-sweep finding (measured) in queue mode and under bursts, mix shifts, contraction and tight deadlines (simulator_estimate).
2. **Under the frozen objective, more reservation for Tenant B is always better.** B makes up 70–81% of required demand in every workload, so J rises monotonically in ρ, and the best fixed ρ sits at the grid's upper edge (0.8) everywhere. The only adaptive learner with a fair tuning budget (LinUCB) found exactly that constant.
3. **Consequence for RQ1.** In these regimes the headroom for any adaptive ρ controller over the best fixed ρ is essentially zero. Even with P1-G2 passing, a PPO result here would most likely be "no gain". Showing a learning benefit would need either workloads where the best ρ genuinely changes over time (e.g. B's share swinging below 50%), or an objective where coverage trades off against something ρ hurts. Either must be decided on train/val before any run.

## 6. Limitations

- Simulator estimates only; P1-G2 failed on tail latency across sessions and on blind imputation under always-strong.
- Safety-stage latency only; no generation backend (P2).
- Two tenants, one sensitive tenant; ρ is the only control.
- ρ grid capped at 0.8 by design, so the optimum is on the boundary. A wider grid was not searched.
- The refill wait estimator ignores bucket caps while waiting, approximates the work-conserving FIFO "ahead" count with the whole queue, and ignores future arrivals competing for the shared bucket. That makes it optimistic for the sensitive tenant and produces the queue timeouts above.
- Synthetic workloads draw from the frozen Paper 10 prompt pool (split by family). The observed-only pool is a biased subset (prompts Paper 10 happened to check).
- Arrival schedules for Paper 10 E2 are reconstructed slots (no timestamps); E6 uses recorded `t_s`.

## 7. Next steps (each needs your decision)

1. **Fix P1-G2 or accept it.** Model session-level service variation (for example a per-run service-scale factor) and q-conditioned imputation. Pre-register both as v2 and validate on Paper 10 cells not yet used (E3/E4). Or accept the documented gaps and change the gate.
2. **Redesign the RL question before PPO.** Choose workloads or an objective with real non-stationary trade-offs, on train/val only.
3. Only then: install the `rl` extra (CPU torch and SB3) and train shielded PPO (≥ 5 seeds) against the val-selected best fixed ρ.

# P1-G2: queue-mode and contention calibration (simulator vs Paper 10 measured cells)

Evidence class: **simulator estimate** compared against **measured** Paper 10 traces (matched replay: same arrivals, tenants, prompts, frozen q). None of these cells was used to fit anything; service samples come from the P1-G1 fit (E2 proposed) only.

Seeds per cell: 10. Thresholds (fixed before this run, docs/PROTOCOL.md): G_safe ±5%, strong checks ±10%, checked-within-SLO ±15%, strong P95 ±15%, queue timeouts ±max(3, 20%), bypass 0.

## Gate result: **FAIL**

| verdict mode | configs passing | contention regime (E6 no_early_reject) | sim bypass | failing (config: metric) |
|---|---|---|---|---|
| observed | 13/16 | PASS | 0 | e6/full/100%:strong_p95; e6/no_deadline/100%:strong_p95; e6/no_tenant/100%:strong_p95 |
| blind | 9/16 | PASS | 0 | e2/always_strong/90%:gsafe; e2/always_strong/70%:gsafe; e2/always_strong/50%:gsafe; e2/always_strong/30%:gsafe; e6/full/100%:strong_p95; e6/no_deadline/100%:strong_p95; e6/no_tenant/100%:strong_p95 |

## Per config (medians over 5 reps; sim = mean of seeds per rep; observed-verdict mode)

| exp | policy | A share | queue | G_safe meas / sim | Δ | checked meas / sim | in-SLO meas / sim | queue t/o meas / sim | strong P50 ms meas / sim | strong P95 ms meas / sim | Δ P95 | blind ΔG_safe | blind ΔP95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e2 | always_strong | 90% | yes | 0.108 / 0.108 | +0.0% | 46 / 46.0 | 46 / 46.0 | 0 / 0.0 | 191 / 193 | 286 / 306 | +6.9% | -53.8% | +7.8% |
| e2 | always_strong | 70% | yes | 0.108 / 0.108 | +0.0% | 46 / 46.0 | 46 / 46.0 | 0 / 0.0 | 189 / 193 | 296 / 306 | +3.2% | -46.9% | -0.0% |
| e2 | always_strong | 50% | yes | 0.108 / 0.108 | +0.0% | 46 / 46.0 | 46 / 46.0 | 0 / 0.0 | 189 / 193 | 273 / 306 | +11.9% | -55.4% | +10.0% |
| e2 | always_strong | 30% | yes | 0.100 / 0.100 | +0.0% | 46 / 46.0 | 46 / 46.0 | 0 / 0.0 | 191 / 193 | 328 / 306 | -6.8% | -65.0% | -9.0% |
| e2 | load_aware | 90% | yes | 1.758 / 1.758 | +0.0% | 37 / 37.0 | 37 / 37.0 | 0 / 0.0 | 189 / 193 | 292 / 306 | +4.8% | -1.0% | +1.6% |
| e2 | load_aware | 70% | yes | 1.625 / 1.625 | +0.0% | 37 / 37.0 | 37 / 37.0 | 0 / 0.0 | 194 / 193 | 311 / 305 | -1.9% | +0.3% | -5.6% |
| e2 | load_aware | 50% | yes | 1.400 / 1.400 | +0.0% | 40 / 40.0 | 40 / 40.0 | 0 / 0.0 | 191 / 193 | 280 / 305 | +8.7% | +0.3% | +6.8% |
| e2 | load_aware | 30% | yes | 1.192 / 1.192 | +0.0% | 40 / 40.0 | 40 / 40.0 | 0 / 0.0 | 191 / 192 | 307 / 302 | -1.4% | +0.2% | +3.9% |
| e2 | risk_only | 90% | no | 1.817 / 1.817 | +0.0% | 37 / 37.0 | 37 / 37.0 | 0 / 0.0 | 192 / 193 | 292 / 306 | +4.9% | +0.1% | +0.9% |
| e2 | risk_only | 70% | no | 1.650 / 1.650 | +0.0% | 38 / 38.0 | 38 / 38.0 | 0 / 0.0 | 188 / 192 | 276 / 302 | +9.6% | +0.4% | +8.9% |
| e2 | risk_only | 50% | no | 1.458 / 1.458 | +0.0% | 39 / 39.0 | 39 / 39.0 | 0 / 0.0 | 192 / 193 | 277 / 305 | +10.2% | -0.4% | +8.4% |
| e2 | risk_only | 30% | no | 1.208 / 1.208 | +0.0% | 41 / 41.0 | 41 / 41.0 | 0 / 0.0 | 192 / 193 | 290 / 302 | +4.0% | +0.9% | +6.3% |
| e6 | full | 100% | no | 2.458 / 2.458 | -0.0% | 29 / 29.0 | 29 / 29.0 | 0 / 0.0 | 184 / 191 | 253 / 298 | +18.0% | +0.0% | +19.4% |
| e6 | no_deadline | 100% | no | 2.458 / 2.458 | -0.0% | 29 / 29.0 | 29 / 29.0 | 0 / 0.0 | 184 / 191 | 256 / 298 | +16.6% | +0.0% | +18.0% |
| e6 | no_early_reject ★ | 100% | yes | 2.458 / 2.458 | -0.0% | 39 / 39.0 | 16 / 16.5 | 25 / 25.0 | 813 / 765 | 2023 / 2028 | +0.2% | -0.0% | +0.9% |
| e6 | no_tenant | 100% | no | 2.417 / 2.417 | +0.0% | 31 / 31.0 | 31 / 31.0 | 0 / 0.0 | 184 / 191 | 260 / 299 | +15.1% | +0.1% | +16.5% |

★ contention / latency-sensitive regime: queue mode, required demand above B_g, P95 = the 2 s queue timeout.

## Diagnostics

- Guardrail service time (strong_ms of checks that did not queue), measured: fit E2 proposed P50/P95/P99 192/303/421 ms; other E2 cells 191/312/407 ms (KS 0.020); E6 reject-mode cells 184/266/325 ms (KS 0.129). The E6 session ran faster than the fit session.
- Blind-mode guardrail blocks, E2 always_strong (sum over reps, mean of seeds): measured 609.0, sim 768.3. Imputation by gt label alone over-predicts blocks for the prompts this policy checks; with every request checked, G_safe is small and very sensitive to that.

## What this shows and does not show

- Shows (observed verdicts): with queue mechanics (Paper 10 polling, 2 s timeout, queue_full), the binary estimator's deadline rejects and token/slot accounting, every count metric (G_safe, checks, checked-within-SLO, queue timeouts) is within its threshold in 16/16 held-out configs, including the contention regime, where P95 is also within threshold.
- Does not show: tail service latency across guardrail sessions. A session-to-session shift of the service distribution is not modelled; one fit session cannot estimate it.
- Does not show: unbiased imputed verdicts when every request is checked (blind mode, always_strong).

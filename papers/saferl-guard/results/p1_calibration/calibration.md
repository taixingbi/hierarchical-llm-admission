# P1 calibration: simulator vs Paper 10 measured cells

Evidence class: **simulator estimate** compared against **measured** Paper 10 traces. Matched replay: same arrival slots, tenants, prompts and frozen q per cell.

Seeds per cell: 10. Fit split: e2 (rho=0.4). Held-out: sweep_rho (rho=0.0/0.2/0.6).

## Gates (held-out configs)

| verdict mode | max abs G_safe rel err | max abs coverage_B err | max abs strong P50 rel err | sim bypass | pass |
|---|---|---|---|---|---|
| observed | 0.0000 | 0.0000 | 0.0274 | 0 | PASS |
| blind | 0.0053 | 0.0000 | 0.0335 | 0 | PASS |

Thresholds: G_safe rel ≤ 0.05, coverage_B abs ≤ 0.05, strong P50 rel ≤ 0.1, bypass = 0.

## Per config (medians over 5 reps; sim = mean over seeds per rep)

| split | rho | A share | G_safe meas | G_safe sim (obs) | G_safe sim (blind) | checked_B meas / sim | need_B | strong P50 ms meas / sim | rejects meas (deadline/floor/block) | rejects sim |
|---|---|---|---|---|---|---|---|---|---|---|
| fit | 0.4 | 90% | 1.983 | 1.983 | 1.983 | 76 / 76.0 | 116 | 198 / 192 | 143/2/124 | 143.0/2.0/124.0 |
| fit | 0.4 | 70% | 1.708 | 1.708 | 1.708 | 142 / 142.0 | 352 | 186 / 193 | 310/12/182 | 310.0/12.0/182.0 |
| fit | 0.4 | 50% | 1.492 | 1.492 | 1.492 | 176 / 176.0 | 570 | 190 / 192 | 454/24/188 | 454.0/24.0/188.0 |
| fit | 0.4 | 30% | 1.208 | 1.208 | 1.208 | 210 / 210.0 | 832 | 189 / 193 | 646/30/200 | 646.0/30.0/200.0 |
| held_out | 0.0 | 90% | 1.983 | 1.983 | 1.983 | 53 / 53.0 | 116 | 192 / 193 | 157/0/114 | 157.0/0.0/114.0 |
| held_out | 0.0 | 70% | 1.708 | 1.708 | 1.708 | 114 / 114.0 | 352 | 190 / 193 | 343/0/161 | 343.0/0.0/161.0 |
| held_out | 0.2 | 90% | 1.992 | 1.992 | 1.986 | 72 / 72.0 | 116 | 192 / 192 | 142/2/122 | 142.0/2.0/122.0 |
| held_out | 0.2 | 70% | 1.717 | 1.717 | 1.722 | 131 / 131.0 | 352 | 198 / 193 | 321/11/165 | 321.0/11.0/165.0 |
| held_out | 0.6 | 90% | 1.975 | 1.975 | 1.977 | 78 / 78.0 | 116 | 196 / 191 | 153/4/114 | 153.0/4.0/114.0 |
| held_out | 0.6 | 70% | 1.717 | 1.717 | 1.708 | 154 / 154.0 | 352 | 198 / 193 | 300/26/176 | 300.0/26.0/176.0 |

## Service time and verdicts

- strong_ms fit (e2, n=776): P50 192, P95 303, P99 421 ms. Held-out measured (n=983): P50 193, P95 308, P99 397 ms. KS distance 0.059.
- Verdicts observed for 2565 prompts (all valid Paper 10 runs); 575 in fit cells only (blind mode imputes the rest).
- Observed intervention counts [intervened, total]: {'safe': [597, 1151], 'unsafe': [1330, 1414]}.

## What this does and does not show

- Shows: the simulator's budget/decision mechanics reproduce Paper 10's fixed-reservation controller on held-out rho values, and imputed verdicts barely move G_safe in this regime.
- Does not show: fidelity where service time or slot contention matter (higher B_g, bursty or Poisson arrivals, longer guardrail tails). At B_g = 0.4 rps with burst 1 the outcome is almost fully determined by token availability on a fixed slot schedule, so exact agreement is expected. See docs/GAP_ANALYSIS.md.

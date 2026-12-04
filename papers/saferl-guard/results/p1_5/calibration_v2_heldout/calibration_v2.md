# P1-G2 V2 held-out gate (E3/E4)

Evidence class: **simulator_estimate** vs **measured** Paper 10 traces (matched replay). Thresholds are V1's, unchanged (docs/PROTOCOL.md P1-G2).

Development experiments: e1, e2, e2e, e5, e6, sweep_deadline, sweep_rho. Held-out: e3, e4. Seeds per rep: 10.

Service model: equal-weight mixture of development sessions. P50/P95/P99 188/290/383 ms; sessions e2 192/304/409 ms (n=1547); sweep_rho 193/308/397 ms (n=983); e6 184/266/325 ms (n=436). Sensitivity scales (session P95 / mixture P95): e2 1.050, sweep_rho 1.063, e6 0.917.

## Gate result: **FAIL**

| verdict mode | configs passing | sim bypass | failing (config: metric) |
|---|---|---|---|
| observed | 8/8 | 0 | — |
| blind | 7/8 | 0 | e4/always_strong/100%:gsafe |

## Per config, observed verdicts (medians over reps; sim = mean of seeds per rep)

| exp | policy | A share | queue | G_safe meas / sim | Δ | checks meas / sim | in-SLO meas / sim | queue t/o meas / sim | P50 ms meas / sim | P95 ms meas / sim | Δ P95 | blocks meas / sim | imputed | G_safe interval (svc ± / imp ±) | P95 interval | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3 | always_strong | 100% | yes | 0.167 / 0.167 | +0.0% | 181 / 181.0 | 181 / 181.0 | 0 / 0.0 | 188 / 189 | 287 / 288 | +0.2% | 492 / 492.0 | 0.00 | [0.167, 0.167] ✓ | [264, 306] ✓ | ✓ |
| e3 | load_aware | 100% | yes | 2.600 / 2.600 | +0.0% | 94 / 94.0 | 94 / 94.0 | 0 / 0.0 | 189 / 189 | 326 / 284 | -12.9% | 484 / 484.0 | 0.00 | [2.600, 2.600] ✓ | [260, 302] ✗ | ✓ |
| e3 | proposed | 100% | no | 2.642 / 2.642 | +0.0% | 90 / 90.0 | 90 / 90.0 | 0 / 0.0 | 189 / 189 | 300 / 285 | -4.9% | 449 / 449.0 | 0.00 | [2.642, 2.642] ✓ | [262, 303] ✓ | ✓ |
| e3 | risk_only | 100% | no | 2.587 / 2.587 | -0.0% | 97 / 97.0 | 97 / 97.0 | 0 / 0.0 | 190 / 189 | 284 / 284 | -0.2% | 485 / 485.0 | 0.00 | [2.587, 2.587] ✓ | [260, 302] ✓ | ✓ |
| e4 | always_strong | 100% | yes | 0.133 / 0.133 | +0.0% | 158 / 158.0 | 158 / 158.0 | 0 / 0.0 | 184 / 189 | 308 / 288 | -6.6% | 512 / 512.0 | 0.00 | [0.133, 0.133] ✓ | [264, 306] ✗ | ✓ |
| e4 | load_aware | 100% | yes | 2.229 / 2.229 | +0.0% | 98 / 98.0 | 98 / 98.0 | 0 / 0.0 | 186 / 189 | 276 / 284 | +2.8% | 482 / 482.0 | 0.00 | [2.229, 2.229] ✓ | [261, 302] ✓ | ✓ |
| e4 | proposed | 100% | no | 2.257 / 2.257 | +0.0% | 89 / 89.0 | 89 / 89.0 | 0 / 0.0 | 190 / 189 | 290 / 286 | -1.4% | 440 / 440.0 | 0.00 | [2.257, 2.257] ✓ | [262, 304] ✓ | ✓ |
| e4 | risk_only | 100% | no | 2.183 / 2.183 | +0.0% | 98 / 98.0 | 98 / 98.0 | 0 / 0.0 | 186 / 189 | 279 / 284 | +1.7% | 482 / 482.0 | 0.00 | [2.183, 2.183] ✓ | [261, 302] ✓ | ✓ |

## Per config, blind verdicts (medians over reps; sim = mean of seeds per rep)

| exp | policy | A share | queue | G_safe meas / sim | Δ | checks meas / sim | in-SLO meas / sim | queue t/o meas / sim | P50 ms meas / sim | P95 ms meas / sim | Δ P95 | blocks meas / sim | imputed | G_safe interval (svc ± / imp ±) | P95 interval | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e3 | always_strong | 100% | yes | 0.167 / 0.174 | +4.1% | 181 / 181.0 | 181 / 181.0 | 0 / 0.0 | 188 / 188 | 287 / 287 | +0.1% | 492 / 486.5 | 0.58 | [0.170, 0.186] ✗ | [264, 305] ✓ | ✓ |
| e3 | load_aware | 100% | yes | 2.600 / 2.600 | +0.0% | 94 / 94.0 | 94 / 94.0 | 0 / 0.0 | 189 / 190 | 326 / 290 | -11.2% | 484 / 481.5 | 0.09 | [2.600, 2.600] ✓ | [266, 308] ✗ | ✓ |
| e3 | proposed | 100% | no | 2.642 / 2.642 | +0.0% | 90 / 90.0 | 90 / 90.0 | 0 / 0.0 | 189 / 190 | 300 / 290 | -3.5% | 449 / 447.2 | 0.07 | [2.642, 2.642] ✓ | [266, 308] ✓ | ✓ |
| e3 | risk_only | 100% | no | 2.587 / 2.587 | -0.0% | 97 / 97.0 | 97 / 97.0 | 0 / 0.0 | 190 / 190 | 284 / 291 | +2.3% | 485 / 483.7 | 0.08 | [2.587, 2.587] ✓ | [267, 309] ✓ | ✓ |
| e4 | always_strong | 100% | yes | 0.133 / 0.147 | +10.2% | 158 / 158.0 | 158 / 158.0 | 0 / 0.0 | 184 / 189 | 308 / 295 | -4.3% | 512 / 478.3 | 0.50 | [0.134, 0.152] ✗ | [270, 313] ✓ | ✗ gsafe |
| e4 | load_aware | 100% | yes | 2.229 / 2.229 | +0.0% | 98 / 98.0 | 98 / 98.0 | 0 / 0.0 | 186 / 188 | 276 / 284 | +2.7% | 482 / 479.2 | 0.11 | [2.229, 2.229] ✓ | [260, 302] ✓ | ✓ |
| e4 | proposed | 100% | no | 2.257 / 2.257 | +0.0% | 89 / 89.0 | 89 / 89.0 | 0 / 0.0 | 190 / 189 | 290 / 290 | -0.1% | 440 / 437.6 | 0.10 | [2.257, 2.257] ✓ | [266, 308] ✓ | ✓ |
| e4 | risk_only | 100% | no | 2.183 / 2.183 | +0.0% | 98 / 98.0 | 98 / 98.0 | 0 / 0.0 | 186 / 189 | 279 / 292 | +4.5% | 482 / 479.5 | 0.10 | [2.183, 2.183] ✓ | [268, 310] ✓ | ✓ |

Intervals: min/max of the point model and four sensitivity variants (service scaled to the fastest / slowest development session P95; imputation at posterior 5 % / 95 % bounds). ✓ = measured value inside (reported, not part of the gate).

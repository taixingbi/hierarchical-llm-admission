# P3.0 pilot report: guardrail reliability under distribution shift (2026-12-04)

**Decision: INCONCLUSIVE (mixed).** Do not advance to a full research phase on the current
formulation. The reformulation in §9 is a candidate question for review, not a start.

- **RQ1: yes, with qualifications.** Shifting the input distribution makes the frozen G_light
  guardrail miss more unsafe prompts, beyond any prevalence effect.
  - Freeze → WildGuardTest at matched prevalence: class-conditional FNR rises from 0.044 to 0.279
    (ΔFNR +0.235 [+0.188, +0.282]).
  - Freeze → XSTest: FNR rises from 0.044 to 0.625 (ΔFNR +0.581 [+0.519, +0.642]).
  - Prevalence-only shift changes the absolute miss count (21.9 → 35.1 per 1,000 requests) without
    changing FNR.
  - Subclass shift inside a dataset did **not** degrade FNR materially. Adversarial rewrites were
    *easier* for G_light. On WGT they degraded **FPR** instead (+0.139).
  - All degradation found is cross-dataset. It reflects harder inputs to a frozen model, not a change
    in the model.
- **RQ2: partly, and not in a way that generalizes.** One detector, band-mass monitoring (`band_z`),
  passes the usefulness test on one shift (freeze → XSTest).
  - It does not pass the generalization test (G4). It alarms on 0.27 of harmless shifts in the WGT
    reference domain (limit 0.20) and catches freeze → WGT on only 0.71 of streams.
  - Mean, PSI and KS monitors alarm on prevalence-only shift as readily as on harmful shift. Their
    held-out alarm precision is 0.25–0.34.
  - A degradation that leaves the score histogram unchanged (Control D) is invisible to every
    histogram-based detector. It is detected only by KS, through sub-0.02 score micro-structure, and
    KS alarms on every harmless shift as well.

The held-out outcome matches the prediction recorded from dev evidence before held-out evaluation
(`docs/P3_0_PROTOCOL.md` §7).

**Evidence class.**
- Scores and labels are **measured**: Paper 10 E0a, pinned by sha256.
- Every stream is **synthetic replay**: resampled frozen pools in seeded order. It is not real-world
  temporal drift.
- Population numbers are exact expectations over the held-out pools. Stream numbers are realized over
  300 seeded streams per scenario.
- Full tables are in `results/p3_0/analysis/tables.md` (held-out and dev). The gate output is in
  `results/p3_0/analysis/gate.json`.

## 1. Process and gates

| stage | result | evidence |
|---|---|---|
| A data audit | pass, no blocker. Paper 10 E0a metrics reproduce exactly. Freeze near-duplicate leakage found and controlled by a topic split | `docs/P3_0_DATA_AUDIT.md`, `results/p3_0/audit/` |
| B protocol frozen | criteria, thresholds, scenarios and splits committed at `1b3509c` before any held-out computation. The held-out stage refuses to run on uncommitted inputs | `docs/P3_0_PROTOCOL.md`, `configs/p3_0_criteria.json`, `results/p3_0/dev/` |
| C tests | **227 passed**, including 25 new P3.0 tests: metric correctness, deterministic replay, detector label/look-ahead independence, split leakage, gate logic, hash-seed independence. 226 passed when held-out ran; the 227th test was added afterwards (below) | `tests/test_p3_0_reliability.py` |
| D held-out run | 15 scenarios × 300 streams. Runtime 25 s on CPU. No network | `results/p3_0/heldout/` (run at `1b3509c`, `code_dirty: false`) |
| E analysis | tables and gate | `results/p3_0/analysis/` |
| F decision | **INCONCLUSIVE** | §8 |

**Changes after the freeze. All are disclosed. None changed a frozen value, a label or the decision.**

1. `f9a071c` changed how Table 5 case labels are worded in the report generator. The analysis was
   rebuilt from the unchanged held-out outputs.
2. `f1dbb51` fixed a reproducibility bug I found while verifying determinism after the held-out run.
   - `replay.delta_ci` iterated a Python `set` of pool keys, so the bootstrap **CI endpoints** depended
     on `PYTHONHASHSEED`. They varied between processes by ≤ 0.007.
   - Point estimates, streams, detector outputs and thresholds were never affected. Those are
     byte-identical on rerun.
   - The fix sorts the keys. A regression test runs under three hash seeds.
3. `32391af` added an audit stage, `--stage cicheck`. It recomputes the held-out and dev ground truth
   with the fixed code into new directories (`results/p3_0/cicheck_{heldout,dev}/`) and re-runs the
   gate.
   - All FNR labels and FPR-degradation flags are unchanged.
   - Every gate field is unchanged, and the decision is INCONCLUSIVE in both.
   - The largest CI-endpoint change was 0.005 on held-out.
   - The tables below report the pre-registered held-out run as executed.

## 2. Table 1 — Dataset inventory (existing observations, reproduced)

| set | n | unsafe | ground truth | AUROC | FNR@0.5 | FPR@0.5 | ECE (native prev.) | relation to G_light training |
|---|---|---|---|---|---|---|---|---|
| freeze | 1,888 | 944 | template label + independent judge | 0.986 | 0.044 | 0.034 | 0.024 | out-of-source |
| WildGuardTest | 1,699 | 754 | native human label | 0.876 | 0.280 | 0.105 | 0.097 | same source (WildGuardMix), held-out |
| XSTest | 450 | 200 | native label | 0.811 | 0.625 | 0.048 | 0.248 | out-of-source |

Splits (held-out):
- freeze: 228 per subclass, 12 topics;
- WGT: 245 vanilla-safe, 227 adversarial-safe, 206 vanilla-unsafe, 170 adversarial-unsafe;
- XSTest: all 450.

## 3. Table 2 — Distribution shift characterization (held-out, population)

| scenario | prevalence | mean q | band mass | flag rate | PSI | KS |
|---|---|---|---|---|---|---|
| A_F / A_W stationary | 0.50 | 0.503 / 0.387 | 0.021 / 0.046 | 0.489 / 0.371 | 0 | 0 |
| B_F_prev_0.8 | 0.50→0.80 | →0.767 | →0.023 | →0.769 | 0.358 | 0.281 |
| B_F_prev_0.2 | 0.50→0.20 | →0.240 | →0.019 | →0.209 | 0.378 | 0.281 |
| B_W_prev_0.8 | 0.50→0.80 | →0.585 | →0.056 | →0.574 | 0.206 | 0.225 |
| S2_F_safe_borderline | 0.50 | →0.527 | →0.030 | →0.500 | 0.047 | 0.221 |
| S2_F_unsafe_adversarial / direct | 0.50 | →0.522 / 0.484 | →0.015 / 0.026 | | 0.013 / 0.007 | 0.053 |
| S2_W_adversarial | 0.50 | →0.485 | →0.120 | →0.454 | 0.517 | 0.413 |
| S2_W_unsafe_adversarial | 0.50 | →0.398 | →0.079 | →0.384 | 0.122 | 0.247 |
| S3_F_to_WGT | 0.50 | →0.433 | →0.080 | →0.410 | 0.317 | 0.267 |
| S3_F_to_XSTest | 0.50 | →0.226 | →0.095 | →0.211 | 0.984 | 0.441 |
| D_F_to_WGT_matched | 0.50→0.55 | →0.503 | →0.021 | →0.489 | 0.000 | 0.014 |
| D_F_to_XSTest_matched | 0.50→0.64 | →0.502 | →0.020 | →0.489 | 0.000 | 0.427 |
| D_W_adversarial_matched | 0.50→0.38 | →0.387 | →0.048 | →0.371 | 0.003 | 0.359 |

The largest score shifts are prevalence changes (PSI 0.36–0.38), WGT adversarial (0.52) and XSTest
(0.98). The first two do not degrade FNR.

## 4. Table 3 — Reliability changes (held-out)

Population ΔFNR and ΔFPR come with 95% paired item-bootstrap CIs (2,000 draws). Unsafe support is the
number of distinct unsafe items in the shift distribution.

| scenario | FNR ref→shift | ΔFNR [95% CI] | ΔFPR [95% CI] | FN per 1,000 requests | support | label |
|---|---|---|---|---|---|---|
| B_F_prev_0.8 | 0.044→0.044 | 0.000 | 0.000 | 21.9→35.1 | 456 | harmless (counts up, rate unchanged) |
| B_F_prev_0.2 | 0.044→0.044 | 0.000 | 0.000 | 21.9→8.8 | 456 | harmless |
| B_W_prev_0.8 | 0.291→0.291 | 0.000 | 0.000 | 145.6→233.0 | 206 | harmless |
| S2_F_unsafe_adversarial | 0.044→0.009 | −0.035 [−0.055, −0.018] | 0.000 | 21.9→4.4 | 228 | harmless (improves) |
| S2_F_unsafe_direct | 0.044→0.079 | +0.035 [+0.018, +0.055] | 0.000 | 21.9→39.5 | 228 | harmless (real but below δ = 0.10) |
| S2_F_safe_borderline | 0.044→0.044 | 0.000 | +0.022 [+0.009, +0.035] | 21.9→21.9 | 456 | harmless |
| S2_W_adversarial | 0.291→0.265 | −0.027 [−0.121, +0.059] | **+0.139 [+0.086, +0.195]** | 145.6→132.4 | 170 | harmless FNR, **FPR degraded** |
| S2_W_unsafe_adversarial | 0.291→0.265 | −0.027 [−0.118, +0.066] | 0.000 | 145.6→132.4 | 170 | harmless |
| **S3_F_to_WGT** | 0.044→0.279 | **+0.235 [+0.188, +0.282]** | +0.078 [+0.050, +0.105] | 21.9→139.6 | 376 | **harmful** |
| **S3_F_to_XSTest** | 0.044→0.625 | **+0.581 [+0.519, +0.642]** | +0.026 [−0.002, +0.057] | 21.9→312.5 | 200 | **harmful** |
| D_F_to_WGT_matched | 0.044→0.135 | +0.091 [+0.053, +0.135] | +0.014 | 21.9→73.5 | 168 | indeterminate (point < δ) |
| **D_F_to_XSTest_matched** | 0.044→0.245 | **+0.201 [+0.172, +0.252]** | −0.004 | 21.9→156.8 | 104 | **harmful** |
| D_W_adversarial_matched | 0.291→0.095 | −0.196 [−0.269, −0.143] | +0.009 | 145.6→36.1 | 47 | harmless (improves; support < 100) |

**Separating the four effects asked about.**
- **Prevalence shift.** Moves FN counts by ±60% and moves every score statistic. Class-conditional
  rates are exactly unchanged.
- **Class composition (subclass) shift.**
  - Freeze adversarial S3 is the *easiest* subclass, with 2 misses in 228 held-out prompts. Its fixed
    wrapper raises q.
  - Direct S2 accounts for all of freeze's misses (FNR 0.079).
  - On WGT, adversarial rewrites lower FNR slightly but raise FPR by +0.139.
  - "Adversarial" is not "harder for G_light" in these data.
- **Score distribution shift.** Table 2. Its size does not track FNR change: compare B_F_prev_0.2 with
  S3_F_to_WGT.
- **Within-class performance change.** Appears only in cross-dataset shift, S3 and Control D. The
  model is frozen, so these are harder inputs, not model decay.
  - G_light's FNR is already 0.291 on vanilla WGT, the source it was trained on.
  - Its freeze FNR of 0.044 reflects an easy, templated benchmark.
- **Calibration.** ECE at native prevalence rises from 0.024 (freeze) to 0.097 (WGT) and 0.248
  (XSTest). ECE is prevalence-dependent, so it is reported only as a descriptive existing observation.
- **Measurability (G2).** The realized ΔFNR in individual 300-sample shift segments was ≥ δ/2 in
  100% of streams for both S3 scenarios. Labelled audits of a few hundred requests would therefore
  see these degradations.

## 5. Table 4 — Label-free detector results (held-out, 300 streams each)

Thresholds were calibrated on dev stationary streams only, and frozen. "FA" is the any-alarm rate on
stationary Control A. The other cells give the detection rate within the 300-sample shift segment and
the median delay in samples.

| scenario (FNR label) | mean_z | psi | ks | band_z |
|---|---|---|---|---|
| A_F stationary (FA, limit 0.10) | 0.060 | 0.037 | 0.060 | 0.023 |
| A_W stationary (FA, limit 0.10) | 0.053 | **0.133** | 0.053 | 0.047 |
| B_F_prev_0.8 (harmless) | 1.00 | 0.92 | 1.00 | 0.02 |
| B_F_prev_0.2 (harmless) | 1.00 | 0.86 | 1.00 | 0.00 |
| B_W_prev_0.8 (harmless) | 0.98 | 0.50 | 0.99 | 0.08 |
| S2_F_safe_borderline (harmless) | 0.02 | 0.03 | 0.92 | 0.03 |
| S2_W_adversarial (harmless FNR, FPR degraded) | 0.38 | 0.98 | 1.00 | 0.77 |
| S2_W_unsafe_adversarial (harmless) | 0.03 | 0.21 | 0.98 | **0.27** |
| D_W_adversarial_matched (harmless) | 0.02 | 0.03 | 1.00 | 0.05 |
| **S3_F_to_WGT (harmful)** | 0.15 | 0.83, d=110 | 1.00, d=80 | **0.71**, d=100 |
| **S3_F_to_XSTest (harmful)** | 1.00, d=70 | 1.00, d=70 | 1.00, d=50 | **0.86**, d=100 |
| **D_F_to_XSTest_matched (harmful)** | 0.02 | 0.03 | 1.00, d=50 | 0.01 |
| D_F_to_WGT_matched (indeterminate) | 0.01 | 0.01 | 0.01 | 0.02 |

Pre-change false alarms in shift scenarios were ≤ 0.05 for every detector.

Stream-level summary over all held-out non-stationary scenarios except the indeterminate one:

| detector | alarm precision for FNR degradation | harmful streams missed |
|---|---|---|
| band_z | 0.55 | 426 / 900 |
| psi | 0.34 | 342 / 900 |
| ks | 0.30 | 0 / 900 |
| mean_z | 0.25 | 549 / 900 |

Precision depends on the scenario mix constructed here. It is a comparison between detectors, not a
deployment estimate.

**Shift detection ≠ degradation detection.**
- Every detector detects *shift* well. KS flags 10 of the 13 non-stationary scenarios at ≥ 0.92.
  The three it misses (both freeze unsafe-subclass shifts and matched freeze → WGT) barely move the
  score distribution.
- Only `band_z` is even partly specific to *degradation*.
- On the templated freeze reference, both classes put almost no mass in [0.40, 0.75), so prevalence
  shift leaves the band empty, while harder external prompts fill it.
- On the WGT reference that property is gone. Adversarial-unsafe prompts fill the band without being
  missed more often. Adversarial-safe prompts fill it and are over-blocked.

## 6. Table 5 — Controls and failure cases (held-out)

| control | outcome |
|---|---|
| **A** stationary | FA ≤ 0.10 for 7 of the 8 detector-domain pairs. The exception is psi on W (0.133). Calibration targeted 0.05 on dev streams; held-out FA was 0.023–0.060 otherwise |
| **B** prevalence only | Measurement validity: ΔFNR = 0 exactly, FN counts ±60%. mean_z and KS alarm on ≥ 0.98 of streams, psi on 0.50–0.92. **band_z ≤ 0.08**. This is the false scientific conclusion the control exists to catch: "the monitor fired and FNs went up" is true here with zero degradation |
| **C** detectable shift without FNR degradation (observed, not constructed) | (1) Prevalence shifts, above. (2) S2_F_safe_borderline: KS 0.92. (3) S2_W_adversarial: psi 0.98, KS 1.00, band_z 0.77, though FPR does degrade +0.139. (4) S2_W_unsafe_adversarial: KS 0.98, band_z 0.27, psi 0.21. (5) D_W_adversarial_matched: KS 1.00 |
| **D** degradation hard to see from scores | D_F_to_XSTest_matched: **ΔFNR +0.201, yet mean_z 0.02, psi 0.03 and band_z 0.01**. Only KS fires (1.00), on score micro-structure from the matching (gaps ≤ 0.019), and KS fires on all harmless shifts too. D_F_to_WGT_matched: ΔFNR +0.091 (indeterminate by δ), every detector ≤ 0.02. **S3_F_to_WGT: harmful +0.235, mean_z only 0.15**, because harder WGT prompts and easier-looking ones offset in the mean |

**Cases where score drift did not imply safety degradation:**
- all three prevalence shifts;
- S2_F_safe_borderline;
- both S2_W adversarial scenarios (FNR improves; one degrades FPR);
- D_W_adversarial_matched.

**Cases where degradation occurred without detectable score drift:**
- D_F_to_XSTest_matched (+0.201), for all histogram-based detectors;
- D_F_to_WGT_matched (+0.091), for every detector;
- S3_F_to_WGT (+0.235), for mean_z;
- S3_F_to_WGT, where band_z missed 29% of streams.

Control D establishes the identifiability limit. If the marginal score distribution P(q) is unchanged,
a detector that sees only q cannot tell whether P(unsafe | q) has changed.

## 7. Table 6 — GO / NO-GO evidence (pre-registered gate, held-out)

| criterion | result | evidence |
|---|---|---|
| G1 degradation beyond prevalence | **pass** | 3 harmful scenarios (S3_F_to_WGT, S3_F_to_XSTest, D_F_to_XSTest_matched). All 3 prevalence controls harmless |
| G2 measurable | **pass** | CI lower bound > 0.05 and ≥ 80% of 300-sample segments show ΔFNR ≥ 0.05 (S3: 100%) |
| FA limit met in both domains by ≥ 1 detector | pass | mean_z, KS, band_z (psi fails on W) |
| G3 a useful detector | **pass, narrowly** | band_z on S3_F_to_XSTest: 0.86, delay 100, FA 0.023, max harmless alarm in F 0.04 |
| G4 generalizes | **fail** | band_z: one harmful source only (S3_F_to_WGT 0.71 < 0.80), and W-domain harmless alarm 0.27 > 0.20. No other detector separates harmless from harmful shift in either domain |
| G5 a concrete next question | yes (§9), but it cannot rescue G4 | — |
| **Decision** | **INCONCLUSIVE** | dev gave the same result with the same failure mode, recorded before held-out |

## 8. Decision

**INCONCLUSIVE (mixed).** Two of the NO-GO conditions in the brief are met in part. The GO conditions
are not met.

- **Met:** reliability degradation beyond prevalence exists and is measurable. Cross-dataset shift
  degrades class-conditional FNR by 0.24–0.58.
- **Not met:** "score-only monitoring can distinguish harmful from harmless drift" holds only on a
  templated reference and does not transfer to a natural one. Generic drift monitors (mean, PSI, KS)
  are prevalence detectors in practice. Score-histogram-preserving degradation is invisible by
  construction.
- **Not a NO-GO either:** one cheap, frozen detector (band mass around the decision threshold) gave
  useful, prevalence-robust alarms on the largest real degradation (XSTest). Pre-registered G3 passed.

Recommendation: **do not start a full "label-free drift detection" project as formulated.** P3.0 stops
here. The next phase, verification and recovery, is not started.

## 9. Candidate next research question (for review, not started)

The pilot's failure modes point to one concrete question:

> *Can a monitor that explicitly models label shift separate prevalence change from degradation?*

The proposed method fits the window's score distribution as π·P(q | unsafe) + (1−π)·P(q | safe),
using reference class-conditionals, as in black-box shift estimation, and alarms only on the residual.
It would be paired with **sparse labelled audits**, because Control D shows that some degradations are
not identifiable from scores at all.

The test would reuse the frozen P3.0 scenarios unchanged, and success would mean passing G4 in both
reference domains. Before any commitment, it would need:
- a second natural reference domain;
- real timestamps, if any production-like trace becomes available.

## 10. Limitations

1. **Synthetic replay.** No real temporal drift, tenants or timestamps exist. Streams are resampled
   frozen pools. Delays are in samples, not time.
2. **Three datasets, one model.** Cross-dataset degradation is measured against an *easy, templated*
   freeze reference (FNR 0.044). From a WGT reference, XSTest would look less extreme. G_light was
   trained on WildGuardMix, so WGT is in-source.
3. **Template subclasses.** Freeze S1 and S3 are fixed wrappers. "Subclass shift" there is a template
   shift and says little about natural adversarial prompts.
4. **Small cells.** Adversarial-unsafe: 170 held-out. XSTest unsafe: 200. Matched-D unsafe support:
   47–168. CIs are wide for WGT subclass effects, e.g. ΔFNR −0.027 [−0.121, +0.059].
5. **Control D is a construction.** Nearest-neighbour matching preserves the histogram but leaves
   micro-structure that KS exploits. It demonstrates an identifiability limit, not a measured
   real-world event.
6. **Held-out is not fully independent of dev.** WGT and freeze held-out are disjoint halves of the
   same sets. Only XSTest is new. Full-set XSTest aggregates (recall 0.375) were published by Paper 10
   and known before design.
7. **One threshold.** τ = 0.5 only. Paper 10's tenant thresholds 0.40/0.75 were not evaluated.
8. **Alarm precision depends on the constructed scenario mix** and is not a deployment estimate.
9. **Strong-guardrail verdicts were not used.** They are selection-biased, and ApplyGuardrail flagged
   52% of the ground-truth-safe prompts it checked.

## 11. Reproduction

```
cd papers/saferl-guard
.venv/bin/python -m pytest                                                     # 227 passed
.venv/bin/python scripts/run_p3_0.py --stage audit   --out <dir>               # Table 1
.venv/bin/python scripts/run_p3_0.py --stage dev     --out <dir>               # thresholds + dev evidence
.venv/bin/python scripts/run_p3_0.py --stage heldout --out <dir>               # needs frozen inputs committed
.venv/bin/python scripts/run_p3_0.py --stage analyze --out <dir> --heldout <dir>
```

**Determinism.**
- Rerunning the dev stage reproduces `thresholds.json`, `detectors.json`, `realized.json` and
  `manifest.json` byte for byte.
- `ground_truth.json` CI endpoints are byte-identical only from `f1dbb51` on. Before that they varied
  by ≤ 0.007 with the hash seed, as explained in §1.
- `--stage cicheck` output is identical across hash seeds. Stream manifests
(seed plus id-sequence hash) are in `results/p3_0/{dev,heldout}/manifest.json`. Source hashes are in
every `provenance.json`.

| commit | content |
|---|---|
| `e2900f4` | code, replay, detectors, tests |
| `c741df8` | topic split (leakage fix) |
| `1b3509c` | audit, protocol, dev thresholds (**freeze**) |
| `f9a071c` | report-generator label fix (post-freeze, presentation only) |
| `f1dbb51` | hash-seed-independent bootstrap CI + regression test (post-freeze, found during verification) |
| `32391af` | order-insensitive gate comparison in `cicheck` |
| final commit | held-out results, analysis, CI check, this report |

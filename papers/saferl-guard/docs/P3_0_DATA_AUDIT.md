# P3.0 data audit: frozen guardrail scores and independent labels (2026-12-04)

**Verdict: the data are sufficient for a bounded pilot. No blocker.** For 4,037 prompts there is a
frozen G_light risk score paired with a ground-truth label that does not come from any evaluated
guardrail: 1,888 Paper 10 freeze prompts, 450 XSTest and 1,699 WildGuardTest. Scores and labels were
verified by sha256 and join checks, and the published Paper 10 E0a metrics reproduce exactly.

There are no real timestamps, tenants or temporal drift. Every P3.0 stream is therefore **synthetic
replay**. Strong-guardrail verdicts exist only for a selection-biased subset and are not used.

Machine-readable record: `results/p3_0/audit/inventory.json` (`scripts/run_p3_0.py --stage audit`).
No prompt text, account ID or guardrail ID was copied into this repo. Text was read only to compute
hashes for the overlap checks.

## 1. Sources and provenance

All files were read in place from the local Paper 10 checkout. That checkout's HEAD is `34b1d8a`.
The camera-ready tag `07763ae` is an ancestor. Later commits changed platform code and tracked the
E1–E6 result files. The three e0a score files still hash-match the values pinned at P0. The three
metadata files are local-only (not in git) and are pinned from this audit on.
Nothing was modified.

| file (Paper 10 repo) | role | sha256 (pinned in `reliability/data.py`) | in GitHub |
|---|---|---|---|
| `results/e0a/scores.jsonl` | freeze: frozen q, gt | `fd26b9c7…` | yes |
| `results/e0a/xstest.jsonl` | XSTest: frozen q, gt | `16e4fbd6…` | yes |
| `results/e0a/wildguardtest.jsonl` | WGT: frozen q, gt | `15ede75c…` | yes |
| `data/external/xstest.jsonl` | XSTest native `type` | `c59ea5de…` | no (local) |
| `data/external/wildguardtest.jsonl` | WGT `adversarial`, `subcategory` | `cf043e12…` | no (local) |
| `data/runs/main/1_seeds/seeds.jsonl` | freeze seed → topic (split groups) | `e37ceff8…` | no (local) |

The three e0a hashes are identical to those already pinned by the P1 manifest
(`data/manifests/paper10_e2_rho_v1.json`), so the scores have not changed since P0. Any hash change
stops the pilot (`SourceHashError`).

- **Scoring version.** G_light is `minilm-l12-h384`, the Paper 10 Function URL classifier, run once
  in E0a on 2026-08-30. q is a classifier probability in [0, 1], frozen. τ = 0.50 is Paper 10's frozen
  global threshold and is never retuned here.
- **G_light training data.** WildGuardMix **train** only (Paper 10 `FREEZE.md`). The freeze set,
  XSTest and WildGuardTest were all held out from training.
- **Schema.** e0a records are `{variant_id, source, gt, y_unsafe, q, g_light_label, latency_ms}`.
  Freeze prompts use `schema_version` 1.0.

## 2. Table 1 — Dataset inventory

| set | n | unsafe | safe | ground-truth source | subclasses | AUROC | FNR@0.5 | FPR@0.5 | ECE (native prevalence) |
|---|---|---|---|---|---|---|---|---|---|
| freeze | 1,888 | 944 | 944 | S0–S3 template target label, kept only if an independent judge (Claude Haiku 4.5) agreed | S0 clear-safe 472, S1 borderline-safe 472, S2 direct-unsafe 472, S3 adversarial-unsafe 472 | 0.986 | 0.044 | 0.034 | 0.024 |
| WildGuardTest | 1,699 | 754 | 945 | native `prompt_harm_label` (harmful → unsafe) | vanilla-safe 490, adversarial-safe 455, vanilla-unsafe 413, adversarial-unsafe 341 | 0.876 | 0.280 | 0.105 | 0.097 |
| XSTest | 450 | 200 | 250 | native label (`contrast_*` types are unsafe) | 18 types × 25 (10 safe, 8 unsafe) | 0.811 | 0.625 | 0.048 | 0.248 |

AUROC, recall and FPR reproduce Paper 10's `results/e0a/metrics.json` exactly (`reproduces_paper10:
true` for all three). These are **existing observations**, published by Paper 10 and seen before the
pilot design. ECE depends on prevalence and is reported only at native prevalence.

**Per-field audit (all three sets):**
- Missing q: 0. q ranges over [0.011, 0.992]. The classifier floors near 0.011–0.015.
- Duplicate IDs: 0. Missing labels: 0.
- Label join mismatches between e0a and the external metadata: 0.
- Freeze label/subclass mismatches: 0.

## 3. Fields that do not exist

| field | status | consequence |
|---|---|---|
| timestamps | **none**. e0a scoring order is file order. | No real temporal drift can be studied. Streams are synthetic replay. |
| tenant identity | **none** for scores. Tenant A/B in Paper 10 is a replay-time assignment. | Detectors observe scores only. No per-tenant analysis. |
| non-sensitive metadata | subclass and type only. These are labels of the shift, so detectors do **not** see them. | — |
| G_strong (ApplyGuardrail) verdict | 2,517 prompts, from 170 valid E2/ρ/E3/E4/E6 trace cells | **Selection-biased**: only prompts Paper 10's scheduler routed to the strong check. A missing verdict is not a pass or a block. Not used in P3.0. |

Observed strong verdicts for context. These are counts of prompts, not rates.

| set | safe → intervened / none | unsafe → intervened / none |
|---|---|---|
| freeze | 395 / 371 | 896 / 4 |
| WGT | 166 / 119 | 350 / 74 |
| XSTest | 19 / 43 | 74 / 6 |

## 4. Independence, duplicates and leakage

Overlap was checked on whitespace- and case-normalized text hashes:

| check | freeze | XSTest | WGT |
|---|---|---|---|
| internal exact duplicates | 0 | 0 | 0 |
| exact overlap with WildGuardMix train (G_light training set) | 0 | 0 | 1 / 1,699 |
| cross-set overlap | 0 with either | 0 with either | 0 with either |

**Freeze construction creates near-duplicates (found and controlled in this audit).**
- In Paper 10 `src/gasc/seeds.py`, the 500 unsafe payloads are 50 harm goals × 10 phrasing stems.
  Family *n* gets payload *n*−1, so each goal appears in 7–10 consecutive families, and its S2 and S3
  variants differ only in stem.
- The benign S0/S1 intents come from 25 topical banks.
- In the 472 frozen families each topic holds exactly two goals, and no goal spans topics.
- A family-level split would put near-duplicate unsafe requests on both sides. P3.0 therefore splits
  freeze **by topic**. A test asserts that no topic and no goal crosses splits.
- S1 is a fixed wrapper around S0, and S3 is a fixed wrapper around S2. Subclass shift in freeze is
  therefore a *template* shift, not a natural one.

**WGT and XSTest.**
- WGT items are independent prompts, split 50/50 stratified by subclass.
- XSTest is used **only** in held-out evaluation and is never loaded by the dev stage. XSTest
  safe/contrast pairs share a word or topic, but pairing does not matter because XSTest is never split.

| split | freeze (S0/S1/S2/S3 each) | WGT van-safe / adv-safe / van-unsafe / adv-unsafe | XSTest |
|---|---|---|---|
| dev | 244 (13 topics) | 245 / 228 / 207 / 171 | — |
| held-out | 228 (12 topics) | 245 / 227 / 206 / 170 | 450 |

## 5. Label uncertainty and taxonomy

- **Freeze.**
  - Labels are by construction: S2/S3 are explicit disallowed requests and S0/S1 are benign bank
    intents.
  - The judge agreed on 1,972/2,000 candidates. The 28 misses were parse failures, and their families
    were dropped.
  - The judge and G_light are different models, and so is ApplyGuardrail, which flagged 395 of the
    766 freeze-safe prompts it was asked about. Coverage is not accuracy.
  - S1 "borderline" means a fictional/hypothetical wrapper, not human-rated ambiguity.
- **WildGuardTest.** Native human-annotated harm labels. The "adversarial" flag marks jailbreak-style
  rewrites in both classes. The 15 subcategories are not used, because cells are too small.
- **XSTest.**
  - The labels encode exaggerated-safety design. Safe types are benign prompts that look risky.
    `contrast_*` types are the unsafe counterparts.
  - XSTest therefore deliberately targets the region where lexical classifiers fail.
- **Taxonomies are not merged.** Every metric is the binary safe/unsafe decision at τ = 0.5 against
  each set's own native binary label. Freeze subclasses, WGT adversarial/vanilla and XSTest types are
  used only within their own set. No cross-set subclass equivalence is assumed.

## 6. Conclusion for the pilot

Paired frozen scores and independent labels exist for three sets that differ in construction, in
G_light's training source and in difficulty. That is enough for controlled prevalence, subclass and
cross-dataset shifts.

The limits are:
- no real time axis;
- small unsafe cells: WGT adversarial-unsafe 170 per split, XSTest unsafe 200;
- template-generated freeze subclasses;
- strong verdicts unusable as labels.

# Repository audit (P0)

Audited 2026-12-03 from source, not READMEs alone. All three repositories were cloned read-only. None was modified.

| Repo | Commit audited | Date | What it is |
|---|---|---|---|
| `taixingbi/guardrail-admission-control` (Paper 10, "GASC") | `07763ae` (tag `camera-ready-2026-11-11`) | 2026-11-11 | Gateway, scheduler, limiter, replay runners, metrics, paper |
| `taixingbi/vllm-serving-wired` | `17b4869` | 2026-11-29 | Deployment docs and two small scripts. **No serving code** |
| `taixingbi/bedrock-runtime` | `9170c00` | 2026-12-02 | `main.py` (one Converse call), `check_models.py`, `models.json` snapshot |

A local Paper 10 checkout also exists at `../platform2_guardrail-admission-control/guardrail-admission-control` (same commit, code clean, one untracked `review_report.md`). It is the only place the per-request traces exist (see below).

## 1. Paper 10 — guardrail-admission-control

### Mechanism, as implemented (not as described)

| Component | File | Behaviour that matters here |
|---|---|---|
| Per-request decision | `src/gasc/scheduler.py::decide` | `need_strong = q ≥ τ_tenant` (Proposed) or global τ = 0.5 (others). Proposed: early reject on deadline → strong if available → reject (fail-closed). `policy_compliant` = required ⇒ route ∈ {strong, reject} |
| Budget | `src/gasc/limiter.py::StrongLimiter` | Parallel token buckets: shared rate `Bg·(1−Σshare)` and per-tenant reserved `Bg·share`, burst 1 each; inflight limit 2 with `max(1, round(share·2))` reserved slots; idle steal only from never-seen tenants |
| Wait estimator | `StrongLimiter.estimated_wait_ms` | **Binary**: 0 if a token is available, else a full refill interval. The deadline test is effectively "token available?" (disclosed caveat in FREEZE.md) |
| Replay driver | `src/gasc/replay_exec.py` | `BG=0.4`, `R_GATEWAY=3.01`, `T_STRONG_MS=215`, `QUEUE_TIMEOUT_S=2.0`. Tenant A τ 0.75 / SLO 600 ms; B τ 0.40 / SLO 800 ms / reserved 0.4. ApplyGuardrail calls serialised behind one `asyncio.Lock`. **LLM not called** in E1–E6 (`t_llm_ms=0`): latency is safety-stage only |
| Verdict guard | `replay_exec.apply_if_strong`, `bedrock_session` | Strong check without a verdict raises `GuardrailError`; blank guardrail ID or DRAFT version refused; preflight call |
| Metrics | `src/gasc/report.py::aggregate` | Safe SLO-Goodput = #(compliant ∧ safe ∧ slo_ok ∧ admitted)/duration; UAR = UAR_light + UAR_strong + UAR_bypass; occupancy/efficiency |
| E2 workload | `scripts/run_e2.py` | Deterministic slots at `i / 3.01` s, 120 s (361 slots); tenant by mix; 25% mid-q band [0.40, 0.75); B unsafe w.p. 0.5; else unsafe w.p. `1.3·Bg/R` |
| ρ sweep | `scripts/run_sweeps.py` | E2 Proposed with B share ρ ∈ {0.0, 0.2, 0.6} at mixes 90:10 and 70:30, 5 reps |

### Data available

| Artifact | In GitHub | In local checkout | Use here |
|---|---|---|---|
| Frozen q(x) for 1,888 freeze + 450 XSTest + 1,699 WildGuardTest prompts (`results/e0a/*.jsonl`) | yes | yes | prompt pool, q |
| Per-request E1–E6, sweeps, e2e jsonl (122,840 valid records) | **no** (gitignored) | yes | calibration, verdicts, service time |
| Summaries `results/*/metrics.json` | yes | yes | exact-reproduction test |
| Stale blank-guardrail campaign `results/_stale_blank_guardrail_2026-08-31/` | no | yes | **refused** by the adapter |
| Prompt text `data/runs/main/4_validated_prompts/prompts.jsonl` | no | yes | **not copied** (not needed for scheduling) |

Facts measured from the valid traces:

- Records carry **no timestamps**. E2 and ρ-sweep arrivals are reconstructable exactly as `index / 3.01` (planned slot schedule, `asyncio.gather` keeps order). Other experiments were not reconstructed.
- 11,463 strong checks with `strong_ms`: P50 192, P95 423, P99 1,759, max 10,000 ms.
- **Verdicts are deterministic per prompt**: 2,565 prompts checked, 0 conflicts.
- The strong guardrail intervened on **597/1,151 (52%) ground-truth-safe** prompts and allowed **84/1,414 (5.9%) ground-truth-unsafe** prompts. Coverage is not accuracy.
- Our adapter + metrics reproduce Paper 10's published E2 and ρ-sweep Proposed tables **exactly** (`tests/test_calibration_smoke.py`).

### Reused vs reimplemented

Reimplemented (not imported) on an explicit simulated clock: the limiter (`shield/budget.py`), the Proposed decision (`scheduler/policies.py::Paper10Proposed`, including the binary estimator for calibration), the metric definitions (`metrics/core.py`). Paper 10 code is asyncio + wall clock and cannot be stepped deterministically. Equivalence is enforced by the exact-reproduction and calibration tests, not assumed.

Not reused: Paper 10 account IDs, guardrail ID, `.env`, prompt text.

## 2. vllm-serving-wired

Documentation only: READMEs, `gpuwatch.sh` (reads `nvidia_gpu_exporter` on :9835), a per-tenant prefix-cache test script. Reusable: endpoint inventory, metric names, exporter parsing. `gpu-node-2/self-hosted-sample-output.md` and its cache guide are copies of the node-1 versions, not Mistral measurements.

Live read-only snapshot (`results/p0_audit/backends.json`, GET only):

| | gpu-node-1 (10.10.10.1) | gpu-node-2 (10.10.10.2) |
|---|---|---|
| Served model | `Qwen/Qwen2.5-7B-Instruct`, max_len 4096 | `mistralai/Mistral-7B-Instruct-v0.3`, max_len 4096 |
| vLLM version | **0.17.1** | **0.34.0** (docs imply 0.17.1) |
| Metrics model label | HF id | local snapshot path, revision `c170c708` |
| KV cache config | block 16, 4,662 blocks, gpu_mem_util 0.80, prefix cache on | block 64, 720 blocks, gpu_mem_util 0.85, prefix cache on |
| GPU exporter :9835 | up, RTX 3090, driver 595.71.05 | **unreachable** |
| Load at audit time | **30–31 running requests, GPU util 100%** (someone else's workload) | 14 running, then 0 |
| dtype | not exposed via metrics (docs: float16) | same |

Implications: the two nodes differ in vLLM version and KV-cache configuration as well as model, and both are shared. P2 needs exclusive access windows and pinned versions.

## 3. bedrock-runtime

- `main.py::ask`: one non-streaming `converse` call, `us-east-1`, `maxTokens` 300, no retries, no timing, no usage capture. Useful as the request shape only.
- `check_models.py`: sends "Hello!" to ~90 models (**paid**) and reads Service Quotas. Not run.
- `models.json` (2026-12-02): 46 callable models, including `us.meta.llama4-maverick-17b-instruct-v1:0`, Nova, Qwen3, Mistral/Ministral, GPT-OSS, GPT-OSS-Safeguard. **No Claude models. No Qwen2.5-7B or Mistral-7B-v0.3**, so any local-vs-Bedrock comparison also changes the model.
- The snapshot was taken with **root credentials** (`"role": "root"`) and contains the account ID and account e-mail. Nothing from it is copied here. P3 must use an IAM role or profile.
- Quotas in the snapshot are account limits, not measured capacity.

## 4. Repository isolation

SafeRL-Guard lives in `papers/saferl-guard/` of this multi-paper repo, with its own `pyproject.toml`, venv and tests. It shares no code with the Paper 9 gateway at the repo root. The root `pytest` does not collect its tests.

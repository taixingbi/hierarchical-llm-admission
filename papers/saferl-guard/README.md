# SafeRL-Guard

**Constraint-Preserving Reinforcement Learning for Safety-Aware Scheduling Across Local and Managed LLM Backends**

Can a learned scheduling policy raise multi-tenant Safe SLO-Goodput, deadline performance and sensitive-tenant guardrail coverage while a deterministic shield keeps the hard safety and budget constraints? Negative results count.

Status (2026-12-03): **P1 queue mode and baselines 1–7 done; P1-G2 calibration fails; PPO not trained.** No live traffic sent, no paid calls made. Summary: [docs/P1_REPORT.md](docs/P1_REPORT.md).

| Doc | Contents |
|---|---|
| [docs/REPO_AUDIT.md](docs/REPO_AUDIT.md) | What Paper 10, vllm-serving-wired and bedrock-runtime actually provide |
| [docs/RESEARCH_QUESTIONS.md](docs/RESEARCH_QUESTIONS.md) | RQ1–RQ4; RQ1 is primary |
| [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) | System model, baselines, workloads, metrics, statistics |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | Stage gates, approvals, provenance, evidence ledger, failure-mode matrix |
| [docs/GAP_ANALYSIS.md](docs/GAP_ANALYSIS.md) | Data gaps, limitations, assumptions to confirm |
| [results/p1_calibration/calibration.md](results/p1_calibration/calibration.md) | P1-G1: simulator vs Paper 10 fixed-ρ cells |
| [results/p1_queue_calibration/calibration.md](results/p1_queue_calibration/calibration.md) | P1-G2: queue mode + E6 contention regime (fails) |
| [results/p1_baselines/baselines.md](results/p1_baselines/baselines.md) | Baselines 1–7, test tables, paired stats |
| [docs/P1_REPORT.md](docs/P1_REPORT.md) | P1 status, results, limitations, next decisions |

## Invariant

`r_i = 1 ⇒ action_i ∈ {STRONG, REJECT}`. A required request reaches generation only through a single-use ticket issued after a validated `NONE` verdict. `SafetyShield` ([src/saferl_guard/shield/shield.py](src/saferl_guard/shield/shield.py)) sits outside every policy and fails closed on anything it does not recognise.

## Layout

```
src/saferl_guard/
  shield/      SafetyShield (+ opt-in QUEUED state), GuardrailBudget (token buckets, set_rate, time_to_token)
  scheduler/   Paper10Proposed / Paper10Policy, DeadlineQueueScheduler, queue disciplines,
               controllers: FixedRho, AdaptiveEWMA, LinUCB
  env/         discrete-event simulator, verdict/service models, Gymnasium env
  workloads/   Paper 10 trace adapter, family-split workload generator
  metrics/     Safe SLO-Goodput, coverage, UAR split, deadline miss, waste
  evaluation/  calibration (G1), calibration_queue (G2), runner (workloads, baselines), stats, provenance
  backends/    BackendAdapter contract (no live client yet)
  rl/          empty until P1 gates pass
scripts/       inspect_backends.py (GET-only), build_traces.py, calibrate.py
configs/       local.yaml, bedrock.yaml (not approved), experiments.yaml
data/manifests/  committed hashes of the Paper 10 import and splits
```

## Setup

```bash
cd papers/saferl-guard
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Paper 10 traces are read from `../platform2_guardrail-admission-control/guardrail-admission-control` (next to this repo). Set `SAFERL_PAPER10_ROOT` to point elsewhere. Calibration tests skip if it is missing.

## Commands

```bash
.venv/bin/python -m pytest                       # all tests incl. Paper 10 replay smoke
.venv/bin/python scripts/build_traces.py         # validate import, write data/manifests/
.venv/bin/python scripts/calibrate.py --out results/p1_calibration_<tag>   # never overwrites
.venv/bin/python scripts/calibrate_queue.py --out results/p1_queue_calibration_<tag>
.venv/bin/python scripts/run_baselines.py --out results/p1_baselines_<tag>
.venv/bin/python scripts/inspect_backends.py --out results/p0_audit/backends_<date>.json  # GET only
```

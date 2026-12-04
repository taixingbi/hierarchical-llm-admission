# SafeRL-Guard

**Constraint-Preserving Reinforcement Learning for Safety-Aware Scheduling Across Local and Managed LLM Backends**

Can a learned scheduling policy raise multi-tenant Safe SLO-Goodput, deadline performance and sensitive-tenant guardrail coverage while a deterministic shield keeps the hard safety and budget constraints? Negative results count.

Status (2026-12-03): **P0 done, P1 foundation in place.** No RL trained, no live traffic sent, no paid calls made.

| Doc | Contents |
|---|---|
| [docs/REPO_AUDIT.md](docs/REPO_AUDIT.md) | What Paper 10, vllm-serving-wired and bedrock-runtime actually provide |
| [docs/RESEARCH_QUESTIONS.md](docs/RESEARCH_QUESTIONS.md) | RQ1–RQ4; RQ1 is primary |
| [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) | System model, baselines, workloads, metrics, statistics |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | Stage gates, approvals, provenance, evidence ledger, failure-mode matrix |
| [docs/GAP_ANALYSIS.md](docs/GAP_ANALYSIS.md) | Data gaps, limitations, assumptions to confirm |
| [results/p1_calibration/calibration.md](results/p1_calibration/calibration.md) | Simulator vs Paper 10 measured cells |

## Invariant

`r_i = 1 ⇒ action_i ∈ {STRONG, REJECT}`. A required request reaches generation only through a single-use ticket issued after a validated `NONE` verdict. `SafetyShield` ([src/saferl_guard/shield/shield.py](src/saferl_guard/shield/shield.py)) sits outside every policy and fails closed on anything it does not recognise.

## Layout

```
src/saferl_guard/
  shield/      SafetyShield, GuardrailBudget (parallel token buckets, conserved refill)
  scheduler/   Paper10Proposed per-request logic, FixedRho controller
  env/         discrete-event simulator, verdict/service models, Gymnasium env
  workloads/   Paper 10 trace adapter, family-split workload generator
  metrics/     Safe SLO-Goodput, coverage, UAR split, deadline miss, waste
  evaluation/  calibration, provenance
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
.venv/bin/python scripts/inspect_backends.py --out results/p0_audit/backends_<date>.json  # GET only
```

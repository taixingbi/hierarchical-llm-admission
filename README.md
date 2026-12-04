# hierarchical-llm-admission

A shared research platform for admission and concurrency control in front of opaque managed LLM APIs (Amazon Bedrock). It uses only signals the gateway can see, with no GPU or KV-cache telemetry. Each paper keeps its own experiment specs, results and write-up under `papers/`. The gateway, load generator, analysis and runner are shared.

```
Open-loop loadgen → LLM gateway (pluggable admission policy) → Bedrock ConverseStream → model
```

## Papers

| Paper | Status | Folder |
|---|---|---|
| SAC 2027: Hierarchical Admission Control for Opaque Multi-Tenant Managed LLM APIs | Experiments locked | [papers/sac2027-hierarchical-admission](papers/sac2027-hierarchical-admission/) |
| SafeRL-Guard: Constraint-Preserving RL for Safety-Aware Scheduling Across Local and Managed LLM Backends | P0 done, P1 foundation | [papers/saferl-guard](papers/saferl-guard/) (self-contained package; own venv and tests) |

## Layout

```
gateway/        FastAPI gateway, limiter, controllers (policies)      shared
loadgen/        open/closed-loop load generator                       shared
analysis/       metrics, knee finding, quota math, plots              shared
scripts/        run_experiment.py: runs a YAML spec end to end         shared
tests/          platform tests (+ spec checks for locked papers)
docs/           platform docs: quota defaults, policy-comparison rules
papers/<slug>/
  README.md     paper status, locked knobs, reproduce commands
  paper.pdf     current draft / camera-ready
  docs/         that paper's experiment design
  experiments/  YAML specs
  results/      run outputs + SUMMARY.md (claims)
papers/_template/  copy this to start a new paper
results/        gitignored scratch for a hand-started gateway
```

### Starting a new paper

```bash
cp -r papers/_template papers/<venue><year>-<short-name>
```

Fill in its README and `docs/experiment-design.md`, add specs to `experiments/`, and run them with `python scripts/run_experiment.py papers/<slug>/experiments/<spec>.yaml`. Results go to `papers/<slug>/results/` automatically.

Rules that keep papers from breaking each other:

- Put new behaviour behind a new policy name or a config flag that defaults off. Do not change what an existing policy does: locked papers cite its numbers.
- Keep a locked paper's specs and results read-only. If a spec has to change, copy it under a new name.
- If a platform change breaks a locked paper's tests, fix the change, not the test.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Use Python 3.11 or 3.12. The pinned stack does not install cleanly on 3.14. After `source .venv/bin/activate`, use `python` (not system `python3`).

AWS credentials in `~/.aws/credentials` must be able to invoke the model. The default is `us.meta.llama4-maverick-17b-instruct-v1:0` (US geo, `us-east-1`). Call Bedrock directly. Do not put `bedrock-inference-mvp` (Lambda Function URL) on this path.

## Smoke

Mock first (no AWS). TTFT will be ~25ms and closed-loop \(C=1\) can do tens of RPS:

```bash
MOCK_BEDROCK=true PYTHONPATH=gateway uvicorn app.main:app --host 127.0.0.1 --port 8080
python -m loadgen.openloop --url http://127.0.0.1:8080 --mode closed_loop --concurrency 1 --measure-s 2 --prompt-class short
```

Then stop that process and start a **real** gateway (no `MOCK_BEDROCK`):

```bash
PYTHONPATH=gateway uvicorn app.main:app --host 127.0.0.1 --port 8080
python -m loadgen.openloop --url http://127.0.0.1:8080 --mode closed_loop --concurrency 1 --measure-s 1 --prompt-class short
```

Real Maverick on `short` (512/128) should look like 1–2 OK requests in 1s, TTFT P95 of a few hundred ms (smoke saw ~360ms), and the gateway log line `Found credentials in shared credentials file`. If you still see ~25ms TTFT or 30+ RPS, the mock server is still bound to :8080.

## Running experiments

```bash
python scripts/run_experiment.py papers/<slug>/experiments/<spec>.yaml [--mock] [--reps N] [--c-knee C --r-knee R --slo-ms S] [--plot] --port 8080
```

The runner starts and stops its own gateway, so stop any uvicorn on the same port first. `--results DIR` overrides the output root.

## Load generator (manual)

```bash
# closed-loop saturation
python -m loadgen.openloop --url http://127.0.0.1:8080 --mode closed_loop --concurrency 8 --warmup-s 60 --measure-s 180 --prompt-class short
# open-loop RPS
python -m loadgen.openloop --url http://127.0.0.1:8080 --mode open_loop --rps 4 --measure-s 180 --prompt-class short
```

## Quota (static context only)

Published Maverick defaults: 800 RPM, 600k TPM, 432M TPD ([docs/maverick-quota-defaults.md](docs/maverick-quota-defaults.md)).

- `short` (640 tok): RPM binds at 13.33 RPS
- `long` (4608 tok): TPM binds at 2.17 RPS

The gateway exposes the gauges `bedrock_rpm_quota`, `bedrock_tpm_quota` and `bedrock_tpd_quota`. No policy uses them to set \(C\).

## Policies

| Name | Role |
|---|---|
| `fixed` | Static \(C\) |
| `retry_backoff` | High static \(C\) + exponential backoff on 429/5xx |
| `gradient` | Adapt \(C\) from TTFT P95 trend |
| `slo_aimd` | \(C+1\) / \(0.7C\) from TTFT P95 and throttle |
| `token_slo_aimd` | SLO-AIMD plus inflight token pressure \(W_t\); optional nested tenant/class caps |
| `tenant_admit` | Static global \(C\) plus nested caps (tests / legacy) |

How to compare policies fairly: [docs/policy-comparison-factors.md](docs/policy-comparison-factors.md).

## Tests

```bash
python -m pytest
```

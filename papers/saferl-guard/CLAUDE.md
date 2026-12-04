# SafeRL-Guard — working rules

- Run everything from `papers/saferl-guard/` with `.venv/bin/python`. The repo-root venv and pytest are Paper 9's.
- Never weaken `SafetyShield` or `GuardrailBudget` to make a policy look better. Any change there needs a new property test first.
- Do not train PPO until P1-G1..G4 in docs/PROTOCOL.md pass. Freeze the reward in PROTOCOL.md before the first run.
- Never call a simulator output an observation. Tag numbers measured / simulator_estimate / inferred / hypothesis.
- Never overwrite a results directory or edit a config key a result cites; add a new one.
- Without explicit user approval: no request to 10.10.10.1/2 other than GET (/v1/models, /version, /metrics, :9835/metrics); no SSH or service changes on the GPU nodes; no Bedrock or AWS call of any kind; no edits to the Paper 10, vllm-serving-wired or bedrock-runtime repos (including the local Paper 10 checkout).
- Paper 10 stale archive `results/_stale_blank_guardrail_2026-08-31/` must never be read as data.
- Do not copy AWS account IDs, account e-mails, guardrail IDs or prompt text into this repo.

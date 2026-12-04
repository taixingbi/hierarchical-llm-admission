# SAC 2027 — Hierarchical Admission Control for Opaque Multi-Tenant Managed LLM APIs

Paper: [paper.pdf](paper.pdf). Locked design: [docs/experiment-design.md](docs/experiment-design.md). Claims: [results/SUMMARY.md](results/SUMMARY.md).

Nested budgets \(C_{global}\), \(C_t\), \(C_{t,c}\) over a token-aware global \(C_g(t)\). Quota is static context, not the control law.

```
Open-loop loadgen → LLM gateway → token-aware \(C_g(t)\) + nested tenant/class admission → Bedrock ConverseStream → Llama 4 Maverick
```

## Status

RQ1 (E1–E4) and RQ2/RQ3 (E5–E7) are done. Do not rerun them. Do not cite v1 `results/e5_noisy_neighbor/` or `results/e6_mixed_class/`. `experiments/e5_quota_pressure.yaml` is retired. `results/e6_ablation/` is an RQ1 appendix, not paper E7.

Derived knobs (from E1, do not re-guess): \(C_{knee}=1\), \(R_{knee}\approx 1.84\) rps, SLO \(\approx 576\) ms (short), 769 ms (long). Do **not** run `e1_sweep.yaml` (C=16/32/64): throughput is already flat at C≥2 and tails explode.

When \(C_{knee}=1\), open-loop at \(0.9 R_{knee}\) with an unbounded wait queue is unstable. E2 offers \(0.5 R_{knee}\) (~0.92 rps) and waiters time out after 2s (`queue_timeout`). Discard any E2 numbers from the killed `fixed_low` run.

## Reproduce

Run from the repo root. Output goes to this paper's `results/<spec name>/` (the runner picks it from the spec path). Completed cells are skipped.

```bash
E=papers/sac2027-hierarchical-admission/experiments
K="--c-knee 1 --r-knee 1.84 --slo-ms 576 --port 8080"

# E1 knee scout (C=1,2,4,8; 1 rep) and replication (C=1,2,4 × 3)
python scripts/run_experiment.py $E/e1_pilot.yaml --port 8080
python scripts/run_experiment.py $E/e1_replication.yaml --slo-ms 576 --port 8080

# E2–E4
python scripts/run_experiment.py $E/e2_static_vs_adaptive.yaml $K   # → results/e2_light_load
python scripts/run_experiment.py $E/e3_dynamic_load.yaml $K         # → results/e3_dynamic_load_v2
python scripts/run_experiment.py $E/e4_token_shift.yaml $K          # → results/e4_token_shift_v2

# E5–E7 (interleaved policies; 5 reps)
python scripts/run_experiment.py $E/e5_noisy_neighbor.yaml $K
python scripts/run_experiment.py $E/e6_mixed_class.yaml $K
python scripts/run_experiment.py $E/e7_joint_interference.yaml $K --reps 5

# P0 overflow-reject control (3 reps; unified immediate reject)
python scripts/run_experiment.py $E/e5_overflow_reject.yaml $K
python scripts/run_experiment.py $E/e6_overflow_reject.yaml $K

# mock dry runs (no AWS)
for s in dryrun dryrun_tenants dryrun_joint dryrun_overflow; do
  python scripts/run_experiment.py $E/$s.yaml --mock --reps 1 --port 8080
done
```

The E1 pilot is healthy when `inflight` matches \(C\), `w_t ≈ C × 640` on `short`, responses are 200, and there are no 429s. If 429s start, stop: that is the 800 RPM cliff, not \(C_{knee}\).

# P2 problem formulation: fairness-constrained safety scheduling with decoupled budget and concurrency

## 1. Audit of the P1/P1.5 resource model (from code, 2026-12-04)

`shield/budget.py::GuardrailBudget` mirrors Paper 10's `StrongLimiter` (commit 07763ae). It is unchanged
and remains the model of record for P1/P1.5.

| # | finding | where | consequence |
|---|---|---|---|
| F1 | A tenant with share s > 0 reserves `max(1, round(s · inflight_limit))` of the inflight slots | `reserved_slots`, `_slot_ok` | the token share also partitions concurrency. ρ = 0.2 already gives B 1 of 2 slots; ρ ≥ 0.75 gives B both, so A is never checked (P1.5: coverage_A = 0 at ρ = 0.8 in all 37 units) |
| F2 | `serialize_guardrail=True` (Paper 10 `api_lock`) | `simulator._start_check` | only one strong check executes at a time, whatever the slot count; "2 slots" is not 2-way concurrency |
| F3 | Idle steal only if the owner "has never been seen this run" | `_idle`, `_token_source` | after B's first request, B's unused reserved refill is lost (non-work-conserving) |
| F4 | Token and slot are acquired atomically by `try_acquire`; release frees the slot | `try_acquire`, `release` | correct and kept: a check needs both |
| F5 | A client-side guardrail timeout releases the slot when the client gives up | `_start_check`, `on_verdict` | V1 is still correct because of F2's lock. Without the lock, the provider would run more than C_g calls at once (found by a P2 property test) |

## 2. Decoupled resource model (P2)

Implemented as `shield/budget_v2.py::DecoupledBudget` and enabled by `SimConfig.resource_model =
"decoupled"`. The default stays `"paper10"`, so P1/P1.5 re-run bit-identically (checked: P1 baselines
21,669 values with 0 mismatches; P1.5 val selection identical, LinUCB hash included).

**Resource A: invocation budget B_g (tokens).**
- Aggregate refill is exactly B_g. B's reserved bucket refills at ρ·B_g and the shared bucket at
  (1 − ρ)·B_g. Every bucket is capped at burst = 1.
- `set_shares` and `set_rate` never create tokens; the rules are identical to V1.
- Cumulative invariant: granted(t) ≤ initial allowance + ∫₀ᵗ B_g(s) ds, checked after every grant.
- Token sources, in order: own reserved bucket → shared bucket → another tenant's reserved bucket.
  The last is allowed only under the explicit **borrow rule**:
  - `idle` (primary): the owner has no request waiting for budget at that instant.
  - `none` (sensitivity variant): never.

  This replaces V1's "never seen this run" rule (F3).

**Resource B: inflight concurrency C_g (slots).**
- C_g physical execution slots, shared by both tenants. ρ never changes slot capacity or ownership.
- An optional explicit partition (`slot_reserve`) is a separate policy knob. It is implemented and
  tested but not used in P2's policy space.
- Without the API lock, C_g checks really execute concurrently.
- A timed-out call keeps its slot until the provider call actually ends. The verdict still fails
  closed at the timeout. This is the `hold`/`unhold` mechanism (F5).

**Resource C: queue scheduling.** Disciplines are independent of token allocation:

| discipline | rule |
|---|---|
| FCFS | strict arrival order; only the head may start |
| FCFS-wc | arrival order, work-conserving: a request that cannot use the available token does not block those behind it |
| strict priority | B first |
| EDF | earliest absolute safety-stage deadline first |
| weighted fair | w_B ∈ {0.3, 0.5, 0.7} |

Deadline-aware admission (`DeadlineQueueScheduler`, refill-based estimate) applies to every queueing
policy.

**Start conditions.** A strong check starts only if all of the following hold:
1. the tenant policy requires it (q ≥ τ_tenant);
2. a valid token exists;
3. a slot is free;
4. the request's queue deadline, arrival + SLO − 215 ms (reserved for service), has not passed.

Otherwise the request is queued, or expired as `queue_timeout`, which is fail-closed (REJECT). Every
admission, verdict and generation still passes through the unchanged `SafetyShield`:
- errors, timeouts, missing or malformed verdicts → REJECT;
- generation tickets are single-use and request-bound.

## 3. Objective (P2)

Primary: maximise Safe SLO-Goodput subject to per-tenant coverage floors and the hard constraints:

```
maximise   G_safe
subject to coverage_A ≥ c_A,  coverage_B ≥ c_B          (episode required-strong coverage)
           policy bypass = 0, budget violations = 0, inflight ≤ C_g   (hard, enforced by the shield/budget)
```

Search and comparisons use the constrained score `S = G_safe − λ·(max(0, c_A − cov_A) + max(0, c_B − cov_B))`
with λ = 10 rps per unit of coverage. G_safe varies by < 0.01 rps across policies, so with λ = 10 any
coverage shortfall dominates: S is effectively lexicographic, feasibility first and then goodput.
A tenant with no required requests counts as fully covered.

- **Thresholds.** c_A and c_B are chosen on validation by the rule in `P2_PROTOCOL.md` §4, then frozen.
- **Feasibility.** Feasibility (mean coverage over the test seeds ≥ thresholds) is reported separately
  from performance, as is the per-episode satisfaction rate.
- **Fallback.** If no static configuration is feasible on validation, the conservative fallback is the
  configuration maximising min(cov_A/c_A, cov_B/c_B).
- **V1 objective.** J_v1 = G_safe + coverage_B is reported only as a labelled diagnostic.

## 4. Changed modelling assumptions and rationale

| change vs P1.5 | rationale | risk / how assessed |
|---|---|---|
| slots shared, not derived from ρ (F1) | the brief's resource separation; ρ = 0.8 must not silently mean "B owns all slots" | RQ1 compares both models on the same traces |
| API lock off; C_g real concurrency (F2) | C_g is defined as simultaneous executions | outside Paper 10's calibrated regime (it had the lock): `lock` sensitivity variant |
| idle-borrow rule (F3) | "unused reserved capacity may be borrowed according to explicitly defined rules" | `borrow_none` variant |
| abandoned calls keep their slot (F5) | physical capacity cannot be freed by a client timeout | property test |
| ρ grid adds 1.0 | under decoupling ρ = 1.0 is meaningful (no shared refill, A borrows idle B tokens) | part of the static grid |
| new objective (constrained G_safe) | J_v1 ignored A; P2 asks for per-tenant protection | J_v1 reported as diagnostic only |

Unchanged: workloads (P1.5 catalog v1, seeds, pools, traces), tenant thresholds τ_A = 0.75 and
τ_B = 0.40, reference SLOs 600/800 ms, the shield, imputation and service models, and episode length
and decision interval.

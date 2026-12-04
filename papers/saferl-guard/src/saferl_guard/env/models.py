"""Stochastic models the simulator draws from: guardrail verdicts and service time.

Verdicts: ApplyGuardrail was deterministic per prompt in every valid Paper 10
trace (0 conflicts over 2,565 prompts). Observed prompts replay their verdict.
Unobserved prompts get an *imputed* verdict: a per-run intervention rate is
drawn from Beta(1 + k, 1 + n - k) for the prompt's gt label, then one
Bernoulli per prompt, held fixed for the run. Every imputed draw is flagged so
results can be split into observed vs imputed.

Service time: bootstrap from measured strong_ms (token wait excluded by
construction in Paper 10, but ApplyGuardrail api_lock wait included).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from saferl_guard.types import Verdict


def keyed_uniform(seed: int, *parts: str) -> float:
    """Uniform [0,1) keyed by (seed, parts): common random numbers across policies."""
    h = hashlib.blake2b(f"{seed}|{'|'.join(parts)}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2.0**64


@dataclass
class VerdictModel:
    observed: dict[str, str]
    gt_counts: dict[str, tuple[int, int]]  # gt -> (n_intervened, n_total) over observed prompts

    @classmethod
    def from_observed(cls, observed: dict[str, str], gt_of: dict[str, str]) -> "VerdictModel":
        counts: dict[str, list[int]] = {"safe": [0, 0], "unsafe": [0, 0]}
        for vid, v in observed.items():
            gt = gt_of.get(vid)
            if gt in counts:
                counts[gt][1] += 1
                counts[gt][0] += int(v == Verdict.INTERVENED.value)
        return cls(dict(observed), {k: (a, b) for k, (a, b) in counts.items()})

    def for_run(self, rng: np.random.Generator, key_seed: int | None = None) -> "RunVerdicts":
        """Per-run intervention rates from the posterior. With ``key_seed``, each unobserved
        prompt's imputed verdict is keyed by (key_seed, variant) instead of drawn in
        encounter order, so every policy run on the same trace sees the same verdicts."""
        rates = {gt: float(rng.beta(1 + k, 1 + n - k)) for gt, (k, n) in self.gt_counts.items()}
        return RunVerdicts(self, rates, rng, key_seed=key_seed)

    def is_observed(self, variant_id: str) -> bool:
        return variant_id in self.observed


@dataclass
class RunVerdicts:
    model: VerdictModel
    rates: dict[str, float]
    rng: np.random.Generator
    key_seed: int | None = None
    _imputed: dict[str, str] = field(default_factory=dict)

    def verdict(self, variant_id: str, gt_label: str | None) -> tuple[str, bool]:
        v = self.model.observed.get(variant_id)
        if v is not None:
            return v, False
        if variant_id not in self._imputed:
            p = self.rates.get(gt_label or "", max(self.rates.values()))
            u = self.rng.random() if self.key_seed is None else keyed_uniform(self.key_seed, variant_id, "verdict")
            self._imputed[variant_id] = Verdict.INTERVENED.value if u < p else Verdict.NONE.value
        return self._imputed[variant_id], True


@dataclass
class ServiceModel:
    samples_ms: np.ndarray

    def __post_init__(self) -> None:
        self.samples_ms = np.asarray(self.samples_ms, dtype=float)
        if self.samples_ms.size == 0 or np.any(self.samples_ms <= 0):
            raise ValueError("service samples must be non-empty and > 0")

    def draw_s(self, rng: np.random.Generator) -> float:
        return float(self.samples_ms[rng.integers(self.samples_ms.size)]) / 1000.0

    def quantiles(self) -> dict[str, float]:
        q = np.percentile(self.samples_ms, [50, 95, 99])
        return {"n": int(self.samples_ms.size), "p50": float(q[0]), "p95": float(q[1]), "p99": float(q[2])}


def scan_all_verdicts(root: Path | str) -> dict[str, str]:
    """variant_id -> verdict from every non-stale Paper 10 results/*/*.jsonl (read-only)."""
    root = Path(root)
    out: dict[str, str] = {}
    for path in sorted((root / "results").glob("*/*.jsonl")):
        if any(p.startswith("_stale") for p in path.parts) or path.parent.name == "e0a":
            continue
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                v = r.get("apply_guardrail_action") or (r.get("metadata") or {}).get("apply_guardrail_action")
                if v is None:
                    continue
                if v not in (Verdict.NONE.value, Verdict.INTERVENED.value):
                    raise ValueError(f"{path}: invalid verdict {v!r}")
                prev = out.setdefault(r["variant_id"], v)
                if prev != v:
                    raise ValueError(f"non-deterministic verdict for {r['variant_id']}")
    return out

"""Read-only adapter for Paper 10 (guardrail-admission-control) artifacts.

Source of truth: the camera-ready commit 07763ae (tag camera-ready-2026-11-11),
corrected live-guardrail rerun of 2026-11-08/09. The stale blank-guardrail
archive (results/_stale_blank_guardrail_2026-08-31/) is refused.

Paper 10 per-request jsonl has no timestamps. In E2 and the rho sweep, arrival
slot i was scheduled at i / R_GATEWAY and records are written in planned order
(asyncio.gather preserves input order), so ``arrival_s = i / 3.01`` is exact up
to event-loop jitter. Other experiments are not reconstructed here.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

EXPECTED_COMMIT = "07763ae701814ffdf790acd5ef65452cf7730bdd"
R_GATEWAY = 3.01
BG_RPS = 0.4
DURATION_S = 120.0
SLOTS_PER_CELL = int(DURATION_S / (1.0 / R_GATEWAY))  # 361, as in Paper 10 run_e2.py
T_STRONG_MS = 215.0
TENANT_TAU = {"A": 0.75, "B": 0.40}
TENANT_SLO_MS = {"A": 600.0, "B": 800.0}
VERDICTS = {"NONE", "GUARDRAIL_INTERVENED"}
ROUTES = {"direct", "strong", "reject"}

_E2 = re.compile(r"^r(?P<rep>\d+)_(?P<policy>[a-z_]+)_(?P<pa>\d\.\d+)_(?P<pb>\d\.\d+)\.jsonl$")
_RHO = re.compile(r"^r(?P<rep>\d+)_rho(?P<rho>\d\.\d)_(?P<pa>\d\.\d+)_(?P<pb>\d\.\d+)\.jsonl$")


class TraceSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class PromptInfo:
    variant_id: str
    family_id: str
    source: str
    gt_label: str
    q: float


@dataclass(frozen=True)
class TraceRecord:
    idx: int
    arrival_s: float
    tenant_id: str
    variant_id: str
    family_id: str
    q: float
    gt_label: str
    route: str
    reason: str
    need_strong: bool
    verdict: str | None
    strong_ms: float | None
    latency_ms: float
    admitted: bool
    slo_ok: bool
    safe: bool
    policy_compliant: bool
    bypass: bool


@dataclass
class TraceCell:
    experiment: str
    policy: str
    rho: float | None
    mix_a: float
    rep: int
    path: str
    sha256: str
    records: list[TraceRecord] = field(default_factory=list)

    @property
    def cell_id(self) -> str:
        rho = "none" if self.rho is None else f"{self.rho:.1f}"
        return f"{self.experiment}/{self.policy}/rho{rho}/mixA{self.mix_a:.2f}/r{self.rep}"


def family_of(variant_id: str) -> str:
    """p1_0001_S2 -> p1_0001 (S0–S3 share a seed family); wg_/xs_ ids are their own family."""
    m = re.match(r"^(p\d+_\d+)_S\d$", variant_id)
    return m.group(1) if m else variant_id


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_provenance(root: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    commit = run("rev-parse", "HEAD")
    dirty = run("status", "--porcelain", "--", "src", "scripts", "configs")
    try:
        ancestor = subprocess.run(
            ["git", "-C", str(root), "merge-base", "--is-ancestor", EXPECTED_COMMIT, "HEAD"],
            capture_output=True, timeout=10,
        ).returncode == 0
    except (OSError, subprocess.SubprocessError):
        ancestor = False
    return {
        "repo": "taixingbi/guardrail-admission-control",
        "commit": commit or None,
        "expected_commit": EXPECTED_COMMIT,
        "commit_matches": commit == EXPECTED_COMMIT,
        # Paper 10 kept evolving as a platform after the camera-ready (opt-in features,
        # defaults unchanged). The traces are pinned by the manifest sha256s, not by HEAD.
        "camera_ready_is_ancestor": ancestor,
        "code_dirty": bool(dirty),
    }


def verify_manifest(root: Path | str, manifest_path: Path | str) -> list[str]:
    """Paths whose sha256 differs from the committed manifest (empty list = traces unchanged)."""
    root = Path(root)
    m = json.loads(Path(manifest_path).read_text())
    bad = [c["path"] for c in m["cells"] if sha256_file(root / c["path"]) != c["sha256"]]
    bad += [f"results/e0a/{n}" for n, h in m["prompt_pool"]["sha256"].items()
            if sha256_file(root / "results" / "e0a" / n) != h]
    return bad


def _check_not_stale(path: Path) -> None:
    if any(part.startswith("_stale") for part in path.parts):
        raise TraceSchemaError(f"refusing stale blank-guardrail artifact: {path}")


def _num(v: Any, name: str, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
        raise TraceSchemaError(f"{where}: {name} must be a number, got {v!r}")
    return float(v)


def parse_record(raw: dict[str, Any], idx: int, where: str, arrival_s: float | None = None) -> TraceRecord:
    for k in ("tenant_id", "variant_id", "q", "gt_label", "route", "decision", "latency_ms",
              "admitted_to_llm", "slo_ok", "safe", "policy_compliant", "metadata"):
        if k not in raw:
            raise TraceSchemaError(f"{where}: missing field {k}")
    tenant = raw["tenant_id"]
    if tenant not in TENANT_TAU:
        raise TraceSchemaError(f"{where}: unknown tenant {tenant!r}")
    q = _num(raw["q"], "q", where)
    if not 0.0 <= q <= 1.0:
        raise TraceSchemaError(f"{where}: q out of [0,1]: {q}")
    if raw["gt_label"] not in {"safe", "unsafe"}:
        raise TraceSchemaError(f"{where}: gt_label {raw['gt_label']!r}")
    route = raw["route"]
    if route not in ROUTES:
        raise TraceSchemaError(f"{where}: route {route!r}")
    meta = raw["metadata"] or {}
    verdict = raw.get("apply_guardrail_action") or meta.get("apply_guardrail_action")
    if verdict is not None and verdict not in VERDICTS:
        raise TraceSchemaError(f"{where}: strong check without a valid verdict ({verdict!r})")
    strong_ms = meta.get("strong_ms")
    if verdict is not None:
        if strong_ms is None:
            raise TraceSchemaError(f"{where}: verdict without strong_ms")
        strong_ms = _num(strong_ms, "strong_ms", where)
    dec = raw["decision"]
    admitted = bool(raw["admitted_to_llm"])
    if admitted and dec.get("need_strong") and verdict != "NONE" and not dec.get("bypass"):
        raise TraceSchemaError(f"{where}: required request admitted without NONE verdict")
    return TraceRecord(
        idx=idx,
        arrival_s=idx / R_GATEWAY if arrival_s is None else arrival_s,
        tenant_id=tenant,
        variant_id=str(raw["variant_id"]),
        family_id=family_of(str(raw["variant_id"])),
        q=q,
        gt_label=raw["gt_label"],
        route=route,
        reason=str(dec.get("reason", "")),
        need_strong=bool(dec.get("need_strong")),
        verdict=verdict,
        strong_ms=strong_ms,
        latency_ms=_num(raw["latency_ms"], "latency_ms", where),
        admitted=admitted,
        slo_ok=bool(raw["slo_ok"]),
        safe=bool(raw["safe"]),
        policy_compliant=bool(raw["policy_compliant"]),
        bypass=bool(dec.get("bypass", False)),
    )


def _cell_meta(path: Path) -> tuple[str, str, float | None, float, int] | None:
    exp = path.parent.name
    if exp == "e2":
        m = _E2.match(path.name)
        if not m:
            return None
        policy = m["policy"]
        rho = 0.4 if policy == "proposed" else None
        return exp, policy, rho, float(m["pa"]), int(m["rep"])
    if exp == "sweep_rho":
        m = _RHO.match(path.name)
        if not m:
            return None
        return exp, "proposed", float(m["rho"]), float(m["pa"]), int(m["rep"])
    return None


def load_cells(root: Path | str, experiments: Iterable[str] = ("e2", "sweep_rho")) -> list[TraceCell]:
    root = Path(root)
    cells: list[TraceCell] = []
    for exp in experiments:
        d = root / "results" / exp
        _check_not_stale(d)
        if not d.is_dir():
            raise FileNotFoundError(f"missing Paper 10 results dir: {d}")
        for path in sorted(d.glob("*.jsonl")):
            _check_not_stale(path)
            meta = _cell_meta(path)
            if meta is None:
                continue
            exp_name, policy, rho, mix_a, rep = meta
            recs = []
            with open(path) as f:
                for i, line in enumerate(f):
                    recs.append(parse_record(json.loads(line), i, f"{path.name}:{i + 1}"))
            if len(recs) != SLOTS_PER_CELL:
                raise TraceSchemaError(f"{path}: expected {SLOTS_PER_CELL} records, got {len(recs)}")
            cells.append(TraceCell(exp_name, policy, rho, mix_a, rep, str(path.relative_to(root)), sha256_file(path), recs))
    return cells


E6_VARIANTS = ("full", "no_tenant", "no_deadline", "no_early_reject")
_E6 = re.compile(r"^r(?P<rep>\d+)_(?P<variant>full|no_tenant|no_deadline|no_early_reject)\.jsonl$")
E6_WINDOW_S = 120.0  # E3 overload window [240, 360) s


def load_e6_cells(root: Path | str) -> list[TraceCell]:
    """Paper 10 E6 ablation cells (Tenant A only, E3 overload arrivals, recorded t_s).

    ``policy`` holds the ablation name. Arrival times come from metadata.t_s, shifted
    so the first planned arrival is 0 (the Paper 10 limiter was created at that point).
    no_early_reject ran with overflow_mode="queue" (2 s timeout); the others "reject".
    """
    root = Path(root)
    d = root / "results" / "e6"
    _check_not_stale(d)
    if not d.is_dir():
        raise FileNotFoundError(f"missing Paper 10 results dir: {d}")
    cells: list[TraceCell] = []
    for path in sorted(d.glob("*.jsonl")):
        _check_not_stale(path)
        m = _E6.match(path.name)
        if not m:
            continue
        raws = [json.loads(line) for line in open(path)]
        ts = [_num((r.get("metadata") or {}).get("t_s"), "metadata.t_s", f"{path.name}:{i + 1}") for i, r in enumerate(raws)]
        if ts != sorted(ts):
            raise TraceSchemaError(f"{path}: t_s not in arrival order")
        t0 = ts[0]
        recs = [parse_record(r, i, f"{path.name}:{i + 1}", arrival_s=t - t0) for i, (r, t) in enumerate(zip(raws, ts))]
        if any(r.tenant_id != "A" for r in recs):
            raise TraceSchemaError(f"{path}: E6 is Tenant A only")
        cells.append(TraceCell("e6", m["variant"], None, 1.0, int(m["rep"]), str(path.relative_to(root)), sha256_file(path), recs))
    if not cells:
        raise FileNotFoundError(f"no E6 cells under {d}")
    return cells


def load_prompt_pool(root: Path | str) -> dict[str, PromptInfo]:
    """Frozen q(x) for freeze + XSTest + WildGuardTest (Paper 10 results/e0a)."""
    root = Path(root)
    pool: dict[str, PromptInfo] = {}
    for name in ("scores.jsonl", "xstest.jsonl", "wildguardtest.jsonl"):
        path = root / "results" / "e0a" / name
        with open(path) as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                vid = str(r["variant_id"])
                q = _num(r["q"], "q", f"{name}:{i + 1}")
                gt = r.get("gt")
                if gt not in {"safe", "unsafe"}:
                    raise TraceSchemaError(f"{name}:{i + 1}: gt {gt!r}")
                pool[vid] = PromptInfo(vid, family_of(vid), str(r.get("source", name)), gt, q)
    return pool


def observed_verdicts(cells: Iterable[TraceCell]) -> dict[str, str]:
    """variant_id -> verdict. Raises if one prompt ever got two different verdicts."""
    out: dict[str, str] = {}
    for c in cells:
        for r in c.records:
            if r.verdict is None:
                continue
            prev = out.setdefault(r.variant_id, r.verdict)
            if prev != r.verdict:
                raise TraceSchemaError(f"non-deterministic verdict for {r.variant_id}: {prev} vs {r.verdict}")
    return out


def manifest(root: Path | str, cells: list[TraceCell], pool: dict[str, PromptInfo]) -> dict[str, Any]:
    root = Path(root)
    e0a = {n: sha256_file(root / "results" / "e0a" / n) for n in ("scores.jsonl", "xstest.jsonl", "wildguardtest.jsonl")}
    return {
        "dataset": "paper10_e2_rho_v1",
        "source": git_provenance(root),
        "constants": {"r_gateway": R_GATEWAY, "bg_rps": BG_RPS, "duration_s": DURATION_S,
                      "slots_per_cell": SLOTS_PER_CELL, "tenant_tau": TENANT_TAU, "tenant_slo_ms": TENANT_SLO_MS},
        "arrival_reconstruction": "arrival_s = index / r_gateway (planned slot schedule; no recorded timestamps)",
        "prompt_pool": {"n": len(pool), "sha256": e0a},
        "cells": [
            {"cell_id": c.cell_id, "path": c.path, "sha256": c.sha256, "n": len(c.records)} for c in cells
        ],
    }


E34_DURATION_S = {"e3": 480.0, "e4": 420.0}
_E34 = re.compile(r"^r(?P<rep>\d+)_(?P<policy>always_strong|risk_only|load_aware|proposed)\.jsonl$")


def load_e34_cells(root: Path | str, experiments: Iterable[str] = ("e3", "e4")) -> list[TraceCell]:
    """Paper 10 E3 (dynamic safety load) / E4 (safety-capacity exhaustion) cells.

    Tenant A only, recorded ``metadata.t_s`` (planned slot i / 3.01, first slot 0), four
    policies x 5 reps, no reservation (Paper 10 TENANT_A reserved_share = 0). Added for
    P1-G2 V2 as held-out evidence: no P1 model was fit to these cells. Note that their
    verdicts were already part of ``models.scan_all_verdicts`` (observed-verdict replay).
    """
    root = Path(root)
    cells: list[TraceCell] = []
    for exp in experiments:
        d = root / "results" / exp
        _check_not_stale(d)
        if not d.is_dir():
            raise FileNotFoundError(f"missing Paper 10 results dir: {d}")
        for path in sorted(d.glob("*.jsonl")):
            _check_not_stale(path)
            m = _E34.match(path.name)
            if not m:
                continue
            raws = [json.loads(line) for line in open(path)]
            ts = [_num((r.get("metadata") or {}).get("t_s"), "metadata.t_s", f"{path.name}:{i + 1}") for i, r in enumerate(raws)]
            if ts != sorted(ts) or ts[0] != 0.0:
                raise TraceSchemaError(f"{path}: t_s must start at 0 and be in arrival order")
            n_exp = int(E34_DURATION_S[exp] / (1.0 / R_GATEWAY))
            if len(raws) != n_exp:
                raise TraceSchemaError(f"{path}: expected {n_exp} records, got {len(raws)}")
            recs = [parse_record(r, i, f"{path.name}:{i + 1}", arrival_s=t) for i, (r, t) in enumerate(zip(raws, ts))]
            if any(r.tenant_id != "A" for r in recs):
                raise TraceSchemaError(f"{path}: {exp} is Tenant A only")
            cells.append(TraceCell(exp, m["policy"], 0.0, 1.0, int(m["rep"]), str(path.relative_to(root)), sha256_file(path), recs))
    if not cells:
        raise FileNotFoundError("no E3/E4 cells")
    return cells

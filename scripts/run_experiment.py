#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.knee import find_knee
from analysis.metrics import load_events, summarize, summarize_groups, tenant_class_key
from analysis.plot import plot_e1, plot_timeseries
from analysis.quota import (
    BEDROCK_RPM_QUOTA,
    BEDROCK_TPM_QUOTA,
    BEDROCK_TPD_QUOTA,
    published_envelopes,
    warn_rps,
)
from loadgen.openloop import Phase, run as run_load


def load_spec(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def expand_spec(spec: dict[str, Any], derived: dict[str, Any]) -> dict[str, Any]:
    r_knee = float(derived.get("r_knee") or spec.get("r_knee") or 0.0)
    c_knee = derived.get("c_knee") if derived.get("c_knee") is not None else spec.get("c_knee")
    for phase in spec.get("phases") or []:
        if phase.get("tenants"):
            for tcfg in phase["tenants"].values():
                if tcfg.get("rps") is None and tcfg.get("rps_frac") is not None:
                    tcfg["rps"] = float(tcfg["rps_frac"]) * r_knee
        if phase.get("rps") is None and phase.get("rps_frac") is not None:
            phase["rps"] = float(phase["rps_frac"]) * r_knee
        if phase.get("prompt_class") is None:
            phase["prompt_class"] = spec.get("workload", {}).get("prompt_class", "short")
    if spec.get("experiment") == "E5" or spec.get("capacity_ref") == "quota":
        spec["_quota_cap_rps"] = published_envelopes()["short"]["rps_cap"]
    if spec.get("offered_rps") is None and spec.get("rps_frac") is not None:
        spec["offered_rps"] = float(spec["rps_frac"]) * r_knee
    spec["_derived"] = {"r_knee": r_knee, "c_knee": c_knee, **derived}
    for phase in spec.get("phases") or []:
        rps_targets: list[tuple[float, str]] = []
        if phase.get("tenants"):
            for tcfg in phase["tenants"].values():
                if tcfg.get("rps"):
                    rps_targets.append((float(tcfg["rps"]), tcfg.get("prompt_class", "short")))
        elif phase.get("rps") is not None:
            rps_targets.append((float(phase["rps"]), phase.get("prompt_class", "short")))
        for rps, cls in rps_targets:
            msg = warn_rps(rps, cls)
            if msg:
                print(f"quota warning: {msg}")
    return spec


def wait_health(url: str, timeout_s: float = 30.0) -> None:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            resp = httpx.get(url.rstrip("/") + "/health", timeout=2.0)
            if resp.status_code == 200:
                return
            last = resp.text
        except Exception as exc:  # noqa: BLE001
            last = str(exc)
        time.sleep(0.2)
    raise RuntimeError(f"gateway did not become healthy: {last}")


def start_gateway(env: dict[str, str], port: int) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    full_env = os.environ.copy()
    full_env.update(env)
    full_env["PYTHONPATH"] = str(ROOT / "gateway") + os.pathsep + full_env.get("PYTHONPATH", "")
    return subprocess.Popen(cmd, cwd=str(ROOT), env=full_env)


def stop_gateway(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def cell_env(spec: dict[str, Any], cell: dict[str, Any], run_id: str, args: argparse.Namespace) -> dict[str, str]:
    settings = spec.get("gateway") or {}
    merged = {**settings, **{k: v for k, v in cell.items() if k != "name"}}
    env = {
        "POLICY": str(merged.get("policy", spec.get("policy", "fixed"))),
        "CONCURRENCY_LIMIT": str(merged.get("concurrency_limit", merged.get("c", spec.get("c", 8)))),
        "C_MIN": str(merged.get("c_min", 1)),
        "C_MAX": str(merged.get("c_max", args.c_max or 64)),
        "TTFT_SLO_MS": str(merged.get("ttft_slo_ms", args.slo_ms or spec.get("ttft_slo_ms") or 2000)),
        "RESULTS_PATH": str(args.results),
        "RUN_ID": run_id,
        "MOCK_BEDROCK": "true" if args.mock else "false",
        "CONTROLLER_WINDOW_S": str(merged.get("controller_window_s", 5)),
        "USE_TOKEN_AWARENESS": str(merged.get("use_token_awareness", True)).lower(),
        "USE_TTFT_SIGNAL": str(merged.get("use_ttft_signal", True)).lower(),
        "USE_THROTTLE_SIGNAL": str(merged.get("use_throttle_signal", True)).lower(),
        "USE_MULTIPLICATIVE_DECREASE": str(merged.get("use_multiplicative_decrease", True)).lower(),
        "USE_DEMAND_GATE": str(merged.get("use_demand_gate", spec.get("use_demand_gate", True))).lower(),
        "BEDROCK_RPM_QUOTA": str(merged.get("bedrock_rpm_quota", BEDROCK_RPM_QUOTA)),
        "BEDROCK_TPM_QUOTA": str(merged.get("bedrock_tpm_quota", BEDROCK_TPM_QUOTA)),
        "BEDROCK_TPD_QUOTA": str(merged.get("bedrock_tpd_quota", BEDROCK_TPD_QUOTA)),
        "QUEUE_MAX": str(merged.get("queue_max", spec.get("queue_max", 16))),
        "QUEUE_TIMEOUT_S": str(merged.get("queue_timeout_s", spec.get("queue_timeout_s", 2.0))),
        "OVERFLOW_MODE": str(merged.get("overflow_mode", spec.get("overflow_mode", "queue"))),
        "MODEL_ID": str(merged.get("model_id", "us.meta.llama4-maverick-17b-instruct-v1:0")),
        "AWS_REGION": str(merged.get("aws_region", "us-east-1")),
        "ADMIT_CAPS": ",".join(str(x) for x in (merged.get("caps") or spec.get("admit_caps") or ["global"])),
        "TENANT_CAPS": json.dumps(_tenant_caps(spec)),
        "CLASS_CAPS": json.dumps(_class_caps(spec)),
        "TENANT_CLASS_CAPS": json.dumps(_tenant_class_caps(spec)),
        "CLASS_SLO_MS": json.dumps(_class_slo(spec, args)),
    }
    if spec.get("c_global") is not None and args.c_max is None:
        env["C_MAX"] = str(spec["c_global"])
        env["CONCURRENCY_LIMIT"] = str(merged.get("c", spec.get("c_global")))
    return env


def _tenant_caps(spec: dict[str, Any]) -> dict[str, int]:
    tenants = spec.get("tenants") or {}
    caps = {str(tid): int(cfg.get("c_max")) for tid, cfg in tenants.items() if cfg.get("c_max") is not None}
    if spec.get("tenant", {}).get("c_max") is not None:
        caps[str(spec["tenant"].get("id", "A"))] = int(spec["tenant"]["c_max"])
    return caps


def _tenant_class_caps(spec: dict[str, Any]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for tid, cfg in (spec.get("tenants") or {}).items():
        classes = cfg.get("classes") or {}
        if classes:
            out[str(tid)] = {str(k): int(v) for k, v in classes.items()}
    tenant = spec.get("tenant") or {}
    classes = tenant.get("classes") or {}
    if classes:
        out[str(tenant.get("id", "A"))] = {str(k): int(v) for k, v in classes.items()}
    nested = spec.get("tenant_class_caps") or {}
    for tid, caps in nested.items():
        out[str(tid)] = {str(k): int(v) for k, v in caps.items()}
    return out


def _class_caps(spec: dict[str, Any]) -> dict[str, int]:
    return {str(k): int(v) for k, v in (spec.get("class_caps") or {}).items()}


def _class_slo(spec: dict[str, Any], args: argparse.Namespace) -> dict[str, float]:
    slo = {str(k): float(v) for k, v in (spec.get("slo") or {}).items()}
    for tid, cfg in (spec.get("tenants") or {}).items():
        cls = cfg.get("class")
        if cls is not None and cfg.get("ttft_slo_ms") is not None:
            slo[str(cls)] = float(cfg["ttft_slo_ms"])
    if args.slo_ms is not None and "short" not in slo:
        slo["short"] = float(args.slo_ms)
    return slo


def phases_for(spec: dict[str, Any], cell: dict[str, Any]) -> list[Phase]:
    return streams_for(spec, cell)[0]


def streams_for(spec: dict[str, Any], cell: dict[str, Any]) -> list[list[Phase]]:
    warmup = float(spec.get("warmup_s", 0))
    measure = float(spec.get("measure_s", 30))
    workload = spec.get("workload") or {}
    default_tenant = str((spec.get("tenant") or {}).get("id") or "default")
    raw_phases = spec.get("phases")
    if raw_phases and (raw_phases[0].get("tenants")):
        tenant_ids: list[str] = []
        for phase in raw_phases:
            for tid in (phase.get("tenants") or {}):
                if tid not in tenant_ids:
                    tenant_ids.append(str(tid))
        streams: list[list[Phase]] = []
        for tid in tenant_ids:
            plist: list[Phase] = []
            for phase in raw_phases:
                tcfg = (phase.get("tenants") or {}).get(tid) or {"rps": 0}
                plist.append(
                    Phase(
                        until_s=float(phase["until_s"]),
                        rps=float(tcfg.get("rps") or 0.0),
                        concurrency=cell.get("c"),
                        prompt_class=tcfg.get("prompt_class", "short"),
                        tenant_id=tid,
                        mix=tcfg.get("mix"),
                    )
                )
            streams.append(plist)
        return streams
    if raw_phases:
        tenant_id = default_tenant if spec.get("tenant") else "default"
        return [
            [
                Phase(
                    until_s=float(p["until_s"]),
                    rps=p.get("rps"),
                    concurrency=p.get("concurrency") or cell.get("c"),
                    prompt_class=p.get("prompt_class", workload.get("prompt_class", "short")),
                    input_tokens=p.get("input_tokens", workload.get("input_tokens")),
                    max_tokens=p.get("max_tokens", workload.get("max_tokens")),
                    tenant_id=tenant_id,
                    mix=p.get("mix"),
                )
                for p in raw_phases
            ]
        ]
    return [
        [
            Phase(
                until_s=warmup + measure,
                rps=cell.get("rps", spec.get("offered_rps")),
                concurrency=cell.get("c") or spec.get("c"),
                prompt_class=workload.get("prompt_class", "short"),
                input_tokens=workload.get("input_tokens"),
                max_tokens=workload.get("max_tokens"),
                tenant_id=default_tenant if spec.get("tenant") else "default",
            )
        ]
    ]


def cells_from_spec(spec: dict[str, Any], derived: dict[str, Any]) -> list[dict[str, Any]]:
    if spec.get("cells"):
        return list(spec["cells"])
    experiment = spec.get("experiment", "")
    if experiment in {"E5_noisy", "E6_mixed", "E7_joint"}:
        c0 = int(spec.get("c_global") or derived.get("c_knee") or 2)
        cells = []
        for policy in spec.get("policies") or []:
            if isinstance(policy, str):
                cells.append({"name": policy, "policy": policy, "c": c0, "caps": ["global"]})
                continue
            cells.append(
                {
                    "name": policy["name"],
                    "policy": policy.get("policy", policy["name"]),
                    "c": int(policy.get("c", c0)),
                    "caps": policy.get("caps") or ["global"],
                }
            )
        return cells
    if experiment == "E1" or spec.get("concurrency"):
        return [{"name": f"c{c}", "policy": "fixed", "c": int(c)} for c in spec["concurrency"]]
    if experiment == "E2":
        if derived.get("c_knee") is None:
            raise SystemExit("E2 needs --c-knee from E1")
        c_knee = int(derived["c_knee"])
        c_low = max(1, c_knee // 2)
        cells = []
        if c_low != c_knee:
            cells.append({"name": "fixed_low", "policy": "fixed", "c": c_low})
        cells.extend(
            [
                {"name": "fixed_knee", "policy": "fixed", "c": c_knee},
                {"name": "fixed_high", "policy": "fixed", "c": max(c_knee * 2, c_knee + 1)},
                {"name": "retry_backoff", "policy": "retry_backoff", "c": max(c_knee * 2, c_knee + 1)},
                {"name": "gradient", "policy": "gradient", "c": c_knee},
                {"name": "slo_aimd", "policy": "slo_aimd", "c": c_knee},
            ]
        )
        return cells
    if experiment == "E6":
        c0 = int(derived.get("c_knee") or spec.get("c") or 8)
        return [
            {"name": "full", "policy": "token_slo_aimd", "c": c0},
            {"name": "minus_token", "policy": "token_slo_aimd", "c": c0, "use_token_awareness": False},
            {"name": "minus_ttft", "policy": "token_slo_aimd", "c": c0, "use_ttft_signal": False},
            {"name": "minus_throttle", "policy": "token_slo_aimd", "c": c0, "use_throttle_signal": False},
            {"name": "minus_md", "policy": "token_slo_aimd", "c": c0, "use_multiplicative_decrease": False},
        ]
    if experiment == "E5" or spec.get("capacity_ref") == "quota":
        cap = float(spec.get("_quota_cap_rps") or published_envelopes()["short"]["rps_cap"])
        c0 = int(derived.get("c_knee") or spec.get("c") or 8)
        cells = []
        for policy in spec.get("policies") or ["slo_aimd"]:
            name = policy if isinstance(policy, str) else policy.get("name")
            for frac in spec.get("load_frac") or [1.0]:
                cells.append(
                    {
                        "name": f"{name}_f{frac}",
                        "policy": name if isinstance(policy, str) else policy.get("policy", name),
                        "c": c0,
                        "rps": float(frac) * cap,
                    }
                )
        return cells
    policies = spec.get("policies") or [spec.get("policy", "slo_aimd")]
    loads = spec.get("load_frac") or [spec.get("rps_frac") or 1.0]
    c0 = derived.get("c_knee") or spec.get("c") or 8
    cells = []
    for policy in policies:
        name = policy if isinstance(policy, str) else policy.get("name")
        for frac in loads:
            cells.append(
                {
                    "name": f"{name}_f{frac}",
                    "policy": name if isinstance(policy, str) else policy.get("policy", name),
                    "c": int(c0),
                    "rps": float(frac) * float(derived.get("r_knee") or 0.0),
                    **({} if isinstance(policy, str) else policy),
                }
            )
    return cells


def cells_for_rep(cells: list[dict[str, Any]], spec: dict[str, Any], rep: int) -> list[dict[str, Any]]:
    """Interleave policies across reps so Bedrock drift is not aliased to one policy."""
    by_name = {c["name"]: c for c in cells}
    schedules = spec.get("policy_schedules") or []
    if schedules:
        order = schedules[(rep - 1) % len(schedules)]
        return [by_name[name] for name in order]
    n = len(cells)
    if n == 0:
        return []
    k = (rep - 1) % n
    return cells[k:] + cells[:k]


def cell_events_path(results: str | Path, spec_name: str, cell_name: str, rep: int) -> Path:
    return Path(results) / spec_name / cell_name / f"rep{rep}" / "events.jsonl"


def cell_already_done(results: str | Path, spec_name: str, cell_name: str, rep: int) -> bool:
    path = cell_events_path(results, spec_name, cell_name, rep)
    return path.exists() and path.stat().st_size > 0


def collect_summaries(out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in out_dir.glob("*/rep*/summary.json"):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    rows.sort(key=lambda r: (str(r.get("cell") or ""), int(r.get("rep") or 0)))
    return rows


def trace_seed_for(spec_name: str, rep: int) -> int:
    import hashlib

    digest = hashlib.sha256(f"{spec_name}:rep{rep}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


class _Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def run_cell(spec: dict[str, Any], cell: dict[str, Any], args: argparse.Namespace, rep: int) -> dict[str, Any]:
    run_id = f"{spec['name']}/{cell['name']}/rep{rep}"
    port = args.port
    url = f"http://127.0.0.1:{port}"
    env = cell_env(spec, cell, run_id, args)
    proc = start_gateway(env, port)
    try:
        wait_health(url)
        streams = streams_for(spec, cell)
        duration = float(spec.get("warmup_s", 0)) + float(spec.get("measure_s", 30))
        if spec.get("phases"):
            duration = max(p.until_s for stream in streams for p in stream)
        load_args = _Args(
            url=url,
            mode=spec.get("mode", "open_loop"),
            rps=cell.get("rps") or spec.get("offered_rps") or 1.0,
            concurrency=int(cell.get("c") or spec.get("c") or spec.get("c_global") or 1),
            warmup_s=0.0,
            measure_s=duration,
            prompt_class=(spec.get("workload") or {}).get("prompt_class", "short"),
            input_tokens=(spec.get("workload") or {}).get("input_tokens"),
            max_tokens=(spec.get("workload") or {}).get("max_tokens"),
            poisson=bool(spec.get("poisson", False)),
            trace_seed=trace_seed_for(spec["name"], rep) if spec.get("replay_traces", spec.get("interleave")) else None,
            phases=[
                {
                    "until_s": p.until_s,
                    "rps": p.rps,
                    "concurrency": p.concurrency,
                    "prompt_class": p.prompt_class,
                    "input_tokens": p.input_tokens,
                    "max_tokens": p.max_tokens,
                    "tenant_id": p.tenant_id,
                    "mix": p.mix,
                }
                for p in streams[0]
            ],
            streams=[
                [
                    {
                        "until_s": p.until_s,
                        "rps": p.rps,
                        "concurrency": p.concurrency,
                        "prompt_class": p.prompt_class,
                        "input_tokens": p.input_tokens,
                        "max_tokens": p.max_tokens,
                        "tenant_id": p.tenant_id,
                        "mix": p.mix,
                    }
                    for p in stream
                ]
                for stream in streams
            ],
        )
        asyncio.run(run_load(load_args))
    finally:
        stop_gateway(proc)
    result_dir = Path(args.results) / run_id
    events = load_events(result_dir)
    summary = summarize(events, warmup_s=float(spec.get("warmup_s", 0)))
    summary["cell"] = cell["name"]
    summary["rep"] = rep
    summary["c"] = cell.get("c")
    summary["policy"] = env["POLICY"]
    summary["by_tenant"] = summarize_groups(events, key="tenant_id")
    summary["by_class"] = summarize_groups(events, key="prompt_class")
    summary["by_tenant_class"] = summarize_groups(events, key_fn=tenant_class_key)
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def default_results_dir(spec_path: str | Path) -> Path:
    """papers/<slug>/experiments/x.yaml -> papers/<slug>/results; anything else -> ./results."""
    spec_path = Path(spec_path).resolve()
    if spec_path.parent.name == "experiments":
        return spec_path.parent.parent / "results"
    return Path("results")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("spec")
    parser.add_argument(
        "--results",
        default=None,
        help="Output root (default: the paper's results/ next to the spec's experiments/ dir)",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--c-knee", type=int, default=None)
    parser.add_argument("--r-knee", type=float, default=None)
    parser.add_argument("--slo-ms", type=float, default=None)
    parser.add_argument("--c-max", type=int, default=None)
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--plot", action="store_true", help="Write matplotlib PNGs after the run")
    args = parser.parse_args()
    if args.results is None:
        args.results = str(default_results_dir(args.spec))
    print(f"results -> {args.results}")

    spec = expand_spec(
        load_spec(Path(args.spec)),
        {"c_knee": args.c_knee, "r_knee": args.r_knee, "slo_ms": args.slo_ms},
    )
    reps = int(args.reps or spec.get("repetitions") or 1)
    cells = cells_from_spec(spec, spec["_derived"])
    summaries: list[dict[str, Any]] = []
    if spec.get("interleave"):
        for rep in range(1, reps + 1):
            for cell in cells_for_rep(cells, spec, rep):
                print(f"== {spec['name']} {cell['name']} rep{rep} ==")
                if cell_already_done(args.results, spec["name"], cell["name"], rep):
                    print("skip existing")
                    continue
                summaries.append(run_cell(spec, cell, args, rep))
    else:
        for cell in cells:
            for rep in range(1, reps + 1):
                print(f"== {spec['name']} {cell['name']} rep{rep} ==")
                if cell_already_done(args.results, spec["name"], cell["name"], rep):
                    print("skip existing")
                    continue
                summaries.append(run_cell(spec, cell, args, rep))

    out_dir = Path(args.results) / spec["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    on_disk = collect_summaries(out_dir)
    if on_disk:
        summaries = on_disk
    payload: dict[str, Any] = {"spec": spec["name"], "summaries": summaries}
    if spec.get("experiment") == "E1":
        by_c: dict[int, list[dict[str, Any]]] = {}
        for row in summaries:
            by_c.setdefault(int(row["c"]), []).append(row)
        points = []
        for c, rows in sorted(by_c.items()):
            live = [r for r in rows if r.get("throughput_rps") is not None]
            if not live:
                continue
            points.append(
                {
                    "c": c,
                    "throughput_rps": sum(r["throughput_rps"] for r in rows) / len(rows),
                    "p95_ttft_ms": sum((r.get("p95_ttft_ms") or 0) for r in rows) / len(rows),
                    "slo_goodput_rps": sum(r.get("slo_goodput_rps") or 0 for r in rows) / len(rows),
                }
            )
        payload["knee"] = find_knee(points)
        if args.plot:
            try:
                plot_e1(points, out_dir / "e1_knee.png")
            except Exception as exc:  # noqa: BLE001
                print(f"e1 plot skipped: {exc}")
        print(json.dumps(payload["knee"], indent=2))
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    series_dir = Path(args.results) / spec["name"]
    if args.plot and summaries:
        last = Path(args.results) / spec["name"] / summaries[-1]["cell"] / f"rep{summaries[-1]['rep']}"
        from analysis.metrics import load_timeseries

        try:
            plot_timeseries(load_timeseries(last), series_dir / "timeseries.png")
        except Exception as exc:  # noqa: BLE001
            print(f"timeseries plot skipped: {exc}")


if __name__ == "__main__":
    main()

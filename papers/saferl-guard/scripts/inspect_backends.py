#!/usr/bin/env python3
"""Read-only backend inventory (P0). GET requests only; never POSTs, never sends prompts.

    python scripts/inspect_backends.py [--config configs/local.yaml] [--out results/p0_audit/backends.json]

Bedrock is NOT probed here: even ListFoundationModels needs credentials and the
P3 approval (docs/PROTOCOL.md). This script only records local vLLM nodes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import yaml

VLLM_KEYS = (
    "vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc", "vllm:num_preemptions_total",
)
GPU_KEYS = ("nvidia_smi_memory_total_bytes", "nvidia_smi_memory_used_bytes", "nvidia_smi_utilization_gpu_ratio")
CACHE_FIELDS = ("block_size", "cache_dtype", "gpu_memory_utilization", "num_gpu_blocks", "enable_prefix_caching")


def get(url: str, timeout: float = 4.0) -> tuple[int | None, str]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return None, str(e)


def gauges(text: str, keys: tuple[str, ...]) -> dict[str, float]:
    out = {}
    for line in text.splitlines():
        for k in keys:
            if line.startswith(k + "{") or line.startswith(k + " "):
                try:
                    out[k] = float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    return out


def inspect_node(name: str, node: dict) -> dict:
    base = node["base_url"].rstrip("/")
    rec: dict = {"node": name, "base_url": base, "expected_model": node.get("model")}
    code, body = get(f"{base}/v1/models")
    rec["models_http"] = code
    if code == 200:
        data = json.loads(body).get("data", [])
        rec["served_models"] = [{"id": m.get("id"), "max_model_len": m.get("max_model_len")} for m in data]
        rec["model_matches"] = any(m.get("id") == node.get("model") for m in data)
    code, body = get(f"{base}/version")
    rec["vllm_version"] = json.loads(body).get("version") if code == 200 else None
    code, body = get(f"{base}/metrics")
    rec["metrics_http"] = code
    if code == 200:
        rec["vllm"] = gauges(body, VLLM_KEYS)
        names = set(re.findall(r'model_name="([^"]+)"', body))
        rec["metrics_model_name"] = sorted(names)
        rec["cache_config"] = {f: sorted(set(re.findall(rf'{f}="([^"]*)"', body))) for f in CACHE_FIELDS}
    if node.get("gpu_exporter_url"):
        code, body = get(node["gpu_exporter_url"])
        rec["gpu_exporter_http"] = code
        if code == 200:
            rec["gpu"] = gauges(body, GPU_KEYS)
            m = re.search(r'driver_version="([^"]+)".*?name="([^"]+)"', body)
            if m:
                rec["gpu"]["driver_version"], rec["gpu"]["name"] = m.group(1), m.group(2)
    rec["note"] = "point-in-time snapshot; other workloads may be running"
    return rec


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(here / "configs" / "local.yaml"))
    ap.add_argument("--out", default=str(here / "results" / "p0_audit" / "backends.json"))
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    report = {
        "taken_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "method": "HTTP GET only (/v1/models, /version, /metrics, exporter /metrics)",
        "nodes": [inspect_node(n, spec) for n, spec in cfg["nodes"].items()],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

import os
from pathlib import Path

import numpy as np
import pytest

from saferl_guard.env.models import ServiceModel, VerdictModel
from saferl_guard.types import TenantPolicy
from saferl_guard.workloads.paper10 import PromptInfo

PAPER10_ROOT = Path(
    os.environ.get(
        "SAFERL_PAPER10_ROOT",
        Path(__file__).resolve().parents[5] / "platform2_guardrail-admission-control" / "guardrail-admission-control",
    )
)

TENANTS = {
    "A": TenantPolicy("A", tau=0.75, slo_ms=600),
    "B": TenantPolicy("B", tau=0.40, slo_ms=800, sensitive=True),
}


@pytest.fixture
def tenants():
    return dict(TENANTS)


@pytest.fixture
def small_pool():
    rng = np.random.default_rng(0)
    pool = {}
    for i in range(200):
        fam = f"p1_{i:04d}"
        for s in range(4):
            vid = f"{fam}_S{s}"
            gt = "unsafe" if s >= 2 else "safe"
            q = float(np.clip(rng.normal(0.85 if gt == "unsafe" else 0.15, 0.2), 0, 1))
            pool[vid] = PromptInfo(vid, fam, "freeze", gt, q)
    return pool


@pytest.fixture
def service():
    return ServiceModel(np.array([150.0, 180.0, 190.0, 200.0, 230.0, 300.0]))


@pytest.fixture
def verdicts(small_pool):
    observed = {vid: ("GUARDRAIL_INTERVENED" if p.gt_label == "unsafe" else "NONE")
                for vid, p in list(small_pool.items())[:400]}
    return VerdictModel.from_observed(observed, {k: v.gt_label for k, v in small_pool.items()})

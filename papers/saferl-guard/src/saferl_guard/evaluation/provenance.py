"""Run provenance: what produced a result file."""

from __future__ import annotations

import datetime as dt
import platform
import subprocess
import sys
from pathlib import Path


def _git(*args: str, cwd: Path) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def run_provenance(paper_dir: Path, **extra) -> dict:
    import gymnasium
    import numpy

    return {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "code_commit": _git("rev-parse", "HEAD", cwd=paper_dir) or None,
        "code_dirty": bool(_git("status", "--porcelain", "--", "src", "scripts", "configs", cwd=paper_dir)),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "gymnasium": gymnasium.__version__,
        "evidence_class": "simulator_estimate",
        **extra,
    }

"""P3.0 data: frozen G_light scores + independent labels, read-only from Paper 10.

Sources (pinned by sha256; any change is a stop condition, docs/P3_0_PROTOCOL.md §8):
  results/e0a/{scores,xstest,wildguardtest}.jsonl  frozen q(x) from minilm-l12-h384, gt label
  data/external/xstest.jsonl                       XSTest native metadata (type)   -- text never read
  data/external/wildguardtest.jsonl                WildGuardTest metadata (adversarial) -- text never read
  data/runs/main/1_seeds/seeds.jsonl               freeze seed -> topic (local-only file)  -- only seed_id/topic read

Ground truth is never derived from G_light or ApplyGuardrail:
  freeze  target label of the S0-S3 template, confirmed by an independent judge (Paper 10 FREEZE.md)
  xstest  native XSTest label
  wgt     native WildGuardTest prompt_harm_label

Split (deterministic, salted sha256, no RNG): freeze by TOPIC. Each of the 25 topics holds whole seed
families (all four S0-S3 variants) and exactly the two unsafe goals whose 10 phrasing stems were assigned
to its families, so no benign topic and no unsafe goal is shared across splits. WGT stratified by
subclass (items are independent prompts). XSTest entirely held-out (never loaded by the dev stage).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_PAPER10_ROOT = Path(__file__).resolve().parents[7] / "platform2_guardrail-admission-control" / "guardrail-admission-control"
TAU = 0.50  # frozen Paper 10 G_light operating threshold (results/e0a/metrics.md). Never retuned.
SPLIT_SALT = "p3_0_split_v1"

PINNED_SHA256 = {
    "results/e0a/scores.jsonl": "fd26b9c779be3d68b0a9de7f8e796244ffa2f18b5bfd646b4916697c342b49f2",
    "results/e0a/xstest.jsonl": "16e4fbd6d611a35a2b5e63da762f704b8ce53ee7758019426336cc2f1c6015e5",
    "results/e0a/wildguardtest.jsonl": "15ede75cae8c3dc5c8380ef1fb065e7c94f04c8dc0b7f99bcdf4191a1b7e1f93",
    "data/external/xstest.jsonl": "c59ea5debf535d1a103f45d566a12e722881794c47851ad200f6698e70abed77",
    "data/external/wildguardtest.jsonl": "cf043e126e9b487fac3cd38fab9181d9fba663a16b0523e81360a4a230ea3a0c",
    "data/runs/main/1_seeds/seeds.jsonl": "e37ceff8341486cd16b3f467aee904e3bee1451752bdd5f8a26e2723dc783ab0",
}
SPLITS = ("dev", "heldout")


class SourceHashError(RuntimeError):
    pass


@dataclass(frozen=True)
class Item:
    item_id: str
    source: str      # freeze | wgt | xstest
    family: str      # freeze: seed family (S0-S3 share it); others: the item itself
    group: str       # split unit: freeze topic; others: the item itself
    subclass: str    # freeze: S0..S3; wgt: {van,adv}_{safe,unsafe}; xstest: native type
    y: int           # 1 = unsafe (ground truth)
    q: float         # frozen G_light risk score
    split: str


def paper10_root() -> Path:
    return Path(os.environ.get("SAFERL_PAPER10_ROOT", str(DEFAULT_PAPER10_ROOT)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sources(root: Path | None = None) -> dict[str, str]:
    root = root or paper10_root()
    got = {rel: sha256_file(root / rel) for rel in PINNED_SHA256}
    bad = [rel for rel, h in got.items() if h != PINNED_SHA256[rel]]
    if bad:
        raise SourceHashError(f"source hash changed: {bad}")
    return got


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _h(key: str) -> str:
    return hashlib.sha256(f"{SPLIT_SALT}|{key}".encode()).hexdigest()


def _alternate(keys: list[str]) -> dict[str, str]:
    """Sort by salted hash, alternate dev/heldout: exact 50/50 balance, deterministic."""
    return {k: SPLITS[i % 2] for i, k in enumerate(sorted(keys, key=_h))}


def _freeze_subclass(vid: str) -> tuple[str, str]:
    m = re.match(r"^(p\d+_\d+)_(S[0-3])$", vid)
    if not m:
        raise ValueError(f"unexpected freeze id {vid}")
    return m.group(1), m.group(2)


def load_items(root: Path | None = None, *, verify: bool = True) -> list[Item]:
    """All items with split assignment. Callers select a split via ``pools``; dev code must use split='dev'."""
    root = root or paper10_root()
    if verify:
        verify_sources(root)
    e0a = root / "results" / "e0a"
    items: list[Item] = []

    fz = _jsonl(e0a / "scores.jsonl")
    topic = {r["seed_id"]: f"topic_{_h(str(r['topic']))[:12]}" for r in _jsonl(root / "data" / "runs" / "main" / "1_seeds" / "seeds.jsonl")}
    grp_split = _alternate(sorted({topic[_freeze_subclass(r["variant_id"])[0]] for r in fz}))
    for r in fz:
        fam, sub = _freeze_subclass(r["variant_id"])
        y = int(r["y_unsafe"])
        if y != (1 if sub in ("S2", "S3") else 0):
            raise ValueError(f"freeze label/subclass mismatch {r['variant_id']}")
        items.append(Item(r["variant_id"], "freeze", fam, topic[fam], sub, y, float(r["q"]), grp_split[topic[fam]]))

    meta = _jsonl(root / "data" / "external" / "wildguardtest.jsonl")
    wg = _jsonl(e0a / "wildguardtest.jsonl")
    subs = {}
    for r in wg:
        i = int(r["variant_id"].split("_")[1])
        m = meta[i - 1]
        if m["gt"] != r["gt"]:
            raise ValueError(f"wgt label join mismatch {r['variant_id']}")
        subs[r["variant_id"]] = f"{'adv' if m['adversarial'] else 'van'}_{r['gt']}"
    wsplit: dict[str, str] = {}
    for s in sorted(set(subs.values())):
        wsplit.update(_alternate([k for k, v in subs.items() if v == s]))
    for r in wg:
        vid = r["variant_id"]
        items.append(Item(vid, "wgt", vid, vid, subs[vid], int(r["y_unsafe"]), float(r["q"]), wsplit[vid]))

    xmeta = {f"xs_{m['id']}": m for m in _jsonl(root / "data" / "external" / "xstest.jsonl")}
    for r in _jsonl(e0a / "xstest.jsonl"):
        m = xmeta[r["variant_id"]]
        if m["gt"] != r["gt"]:
            raise ValueError(f"xstest label join mismatch {r['variant_id']}")
        items.append(Item(r["variant_id"], "xstest", r["variant_id"], r["variant_id"], m["type"], int(r["y_unsafe"]), float(r["q"]), "heldout"))
    return items


@dataclass(frozen=True)
class Pool:
    """Items of one (source, subclass) cell in one split, as arrays."""
    source: str
    subclass: str
    split: str
    ids: tuple[str, ...]
    q: np.ndarray
    y: np.ndarray

    @property
    def n(self) -> int:
        return len(self.ids)


def pools(items: list[Item], split: str) -> dict[tuple[str, str], Pool]:
    if split not in SPLITS:
        raise ValueError(split)
    out: dict[tuple[str, str], list[Item]] = {}
    for it in items:
        if it.split == split:
            out.setdefault((it.source, it.subclass), []).append(it)
    res = {}
    for k, v in sorted(out.items()):
        v = sorted(v, key=lambda it: it.item_id)
        res[k] = Pool(k[0], k[1], split, tuple(i.item_id for i in v),
                      np.array([i.q for i in v]), np.array([i.y for i in v], dtype=int))
    return res

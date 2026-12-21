"""Small shared helpers of the alpha'-0 entry points (CSV, manifests of consumed runs, logging)."""

from __future__ import annotations

import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Iterable, List, Mapping, Optional

import numpy as np

from ..utils.hashing import sha256_file


def read_csv(p: Path) -> List[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: Iterable[Mapping], fields: Optional[List[str]] = None) -> None:
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else ["empty"])
    with open(p, "x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def completed(d: Path) -> dict:
    m = json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))
    if m["status"] != "completed":
        raise SystemExit(f"{d}: not completed")
    return m


def consume(d: Path, files: Iterable[str], inputs: dict) -> dict:
    """Check a consumed run is completed, record SHA256 of its manifest and of the named files."""
    d = Path(d)
    m = completed(d)
    inputs[str(d / "manifest.json")] = sha256_file(d / "manifest.json")
    for f in files:
        inputs[str(d / f)] = sha256_file(d / f)
    return m


def json_safe(x):
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return json_safe(x.tolist())
    return x


def fnum(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def setup_log(run_dir: Path, name: str) -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fh = logging.FileHandler(Path(run_dir) / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(sh)
    return log


def eval_imported() -> bool:
    return any(m == "metric_grounding.eval" or m.startswith("metric_grounding.eval.") for m in sys.modules)

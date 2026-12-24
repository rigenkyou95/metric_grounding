"""Consumption of pinned and of upstream runs (CLAUDE.md Section 8, provenance chain).

A frozen config names the runs it relies on as ``{run, manifest_sha256, ...}``; ``pinned_run`` refuses anything else.
A run made by an earlier stage of the same experiment cannot be named in the frozen config; ``stage_run`` accepts it
only when it completed on a clean commit with the same config file and its data files still have the recorded digest.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Mapping, Tuple

from .hashing import sha256_file, sha256_lines
from .manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest


def tree_digest(folder: Path, pattern: str = "*") -> Tuple[str, Dict[str, str]]:
    """``(digest, {path: sha256})`` of the files of one folder, in name order."""
    files = sorted(p for p in Path(folder).glob(pattern) if p.is_file())
    if not files:
        raise SystemExit(f"{folder}: no files")
    h = {str(p): sha256_file(p) for p in files}
    return sha256_lines([f"{Path(p).name} {x}" for p, x in h.items()]), h


def _manifest(d: Path, inputs: dict) -> dict:
    p = Path(d) / "manifest.json"
    inputs[str(p)] = sha256_file(p)
    m = json.loads(p.read_text(encoding="utf-8"))
    if m["status"] != "completed":
        raise SystemExit(f"{d}: not completed")
    return m


def pinned_run(repo: Path, spec: Mapping, inputs: dict) -> Path:
    """Directory of a run named in the frozen config; every ``*_sha256`` entry besides the manifest one is checked by
    :func:`check_file` / :func:`tree_digest` in the caller."""
    d = (Path(repo) / spec["run"]).resolve()
    _manifest(d, inputs)
    if inputs[str(d / "manifest.json")] != spec["manifest_sha256"]:
        raise SystemExit(f"{d}: manifest differs from the pinned SHA256")
    return d


def check_file(p: Path, sha: str, inputs: dict) -> Path:
    inputs[str(p)] = sha256_file(p)
    if inputs[str(p)] != sha:
        raise SystemExit(f"{p}: SHA256 differs from the recorded one")
    return p


def stage_run(d: Path, stage: str, config_sha: str, inputs: dict, folders: Tuple[str, ...]) -> dict:
    """Resolved ``config.yaml`` of an earlier stage of the same frozen config, after checking its files."""
    from .config import load_yaml

    d = Path(d).resolve()
    m, rc = _manifest(d, inputs), load_yaml(d / "config.yaml")
    if rc["stage"] != stage or rc["config_sha256"] != config_sha:
        raise SystemExit(f"{d}: not a {stage} run of this config")
    if m["git"]["dirty"] is not False:
        raise SystemExit(f"{d}: made on a dirty working tree")
    for f in folders:
        dig, h = tree_digest(d / f)
        if dig != m["extra"][f"{f}_digest"]:
            raise SystemExit(f"{d / f}: files differ from the recorded digest")
        inputs.update(h)
    return rc


class StageRun:
    """One run directory with manifest, log, config snapshot and input hashes; a context manager that always writes the
    manifest (status "completed" or "failed"). ``extra`` goes into the manifest."""

    def __init__(self, repo: Path, outputs_root: Path, name: str, config: dict, inputs: dict, seed: int, argv: list):
        from ..alpha0.common import setup_log
        from .config import dump_yaml

        self.inputs, self.extra, self.name = inputs, {}, name
        self.dir = make_run_dir(outputs_root, name)
        self.log = setup_log(self.dir, name)
        dump_yaml(config, self.dir / "config.yaml")
        self.man = build_manifest(run_name=name, argv=argv, config=config, repo_root=repo, seed=seed)

    def __enter__(self) -> "StageRun":
        self.t0 = time.perf_counter()
        return self

    def digest(self, folder: str) -> None:
        self.extra[f"{folder}_digest"] = tree_digest(self.dir / folder)[0]

    def __exit__(self, exc_type, exc, tb) -> bool:
        status = "completed" if exc_type is None else "failed"
        (self.dir / "input_sha256.json").write_text(json.dumps(self.inputs, indent=0), encoding="utf-8")
        self.man["extra"] = self.extra | {"wall_seconds": round(time.perf_counter() - self.t0, 1)}
        write_manifest(self.dir, finalize_manifest(self.man, status))
        self.log.info("== %s: %s; %s", self.name, status, self.dir)
        return False

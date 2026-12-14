"""R1 input runs by role, and the step E test gate (plan ``docs/r1/r1_ddad_plan.md`` step E).

Kept in ``utils`` because the method-side entry point (``scripts/run_r1_ddad_pairs.py``) must not import the
``eval`` package. The development role reads ``inputs``; the test role reads ``inputs`` with the keys of
``inputs_test`` replacing theirs (the frame and GT runs hold both roles and are shared).
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Union

from .prereg import check_preregistration

PathLike = Union[str, Path]
ROLES = ("development", "test")


def role_inputs(cfg: Mapping, role: str) -> dict:
    """Input run paths for ``role``; the test role needs every key of ``inputs_test`` to exist in ``inputs``."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    out = dict(cfg["inputs"])
    if role == "test":
        extra = set(cfg["inputs_test"]) - set(out)
        if extra:
            raise ValueError(f"inputs_test has keys not in inputs: {sorted(extra)}")
        out.update(cfg["inputs_test"])
    return out


def run_suffix(role: str) -> str:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    return "dev" if role == "development" else "test"


def gate_test(repo: PathLike, cfg: Mapping, config_path: PathLike) -> str:
    """Refuse a test-role run unless the step E document is committed, declares the config SHA256 and the
    tracked working tree is clean (``utils.prereg.check_preregistration``); returns the config SHA256."""
    repo = Path(repo)
    return check_preregistration(repo, repo / cfg["step_e"]["preregistration"], Path(config_path))

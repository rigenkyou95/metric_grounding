"""Functions run inside a guarded worker by ``test_m0_residual.py``. This module imports no evaluation code, so what the
worker reports about ``metric_grounding.eval`` comes from the entry points alone."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_m0_probe  # noqa: E402,F401  (its scoring workers import it)
from run_m0_profiles import guard_state  # noqa: E402


def try_open(p):
    try:
        with open(p, "rb"):
            return "opened"
    except PermissionError:
        return "blocked"
    except FileNotFoundError:
        return "missing"


def state():
    return guard_state()


def import_eval():
    import metric_grounding.eval.m0_rows  # noqa: F401
    return guard_state()

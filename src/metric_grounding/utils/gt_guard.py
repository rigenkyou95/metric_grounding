"""Refuse ground-truth reads during the candidate stage (CLAUDE.md Section 6).

``GroundTruthGuard`` installs a process-wide audit hook (``sys.addaudithook``) that raises
``PermissionError`` whenever, while the guard is active, a file is opened that lies under a
forbidden directory, is a forbidden file, or has a forbidden file name. Audit hooks cannot be
removed, so the hook stays installed and is simply inactive outside the ``with`` block.

It also refuses to start if ``metric_grounding.eval`` is already imported, and fails on exit
if it was imported during the block, so candidate code cannot reach evaluation code.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable, List, Union

PathLike = Union[str, Path]

_EVAL_PACKAGE = "metric_grounding.eval"


def _norm(p: PathLike) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(p)))


def _eval_modules() -> List[str]:
    return [m for m in sys.modules if m == _EVAL_PACKAGE or m.startswith(_EVAL_PACKAGE + ".")]


class GroundTruthGuard:
    _installed = False
    _active: List["GroundTruthGuard"] = []

    def __init__(self, forbidden_dirs: Iterable[PathLike] = (),
                 forbidden_files: Iterable[PathLike] = (),
                 forbidden_names: Iterable[str] = ()):
        self.forbidden_dirs = [_norm(d).rstrip("\\/") + os.sep for d in forbidden_dirs]
        self.forbidden_files = {_norm(f) for f in forbidden_files}
        self.forbidden_names = {os.path.normcase(n) for n in forbidden_names}
        self.blocked: List[str] = []

    def check(self, path: PathLike) -> None:
        p = _norm(path)
        if (any(p.startswith(d) or p + os.sep == d for d in self.forbidden_dirs)
                or p in self.forbidden_files
                or os.path.normcase(os.path.basename(p)) in self.forbidden_names):
            self.blocked.append(p)
            raise PermissionError(f"candidate stage may not open {p}")

    @classmethod
    def _hook(cls, event, args):
        if event != "open" or not cls._active:
            return
        path = args[0]
        if isinstance(path, int):  # file descriptor
            return
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        if isinstance(path, (str, os.PathLike)):
            for guard in cls._active:
                guard.check(path)

    def __enter__(self):
        if _eval_modules():
            raise RuntimeError(f"{_EVAL_PACKAGE} is imported; the candidate stage must run "
                               "in a process without evaluation code")
        if not GroundTruthGuard._installed:
            sys.addaudithook(GroundTruthGuard._hook)
            GroundTruthGuard._installed = True
        GroundTruthGuard._active.append(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        GroundTruthGuard._active.remove(self)
        leaked = _eval_modules()
        if leaked and exc_type is None:
            raise RuntimeError(f"evaluation code imported during candidate stage: {leaked}")
        return False

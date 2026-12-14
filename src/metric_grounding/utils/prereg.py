"""Pre-registration gate for test-scene runs (CLAUDE.md 6.1, E3-DDAD plan Section 8).

A test run is allowed only if
- the pre-registration document is tracked by git and unchanged in the working tree,
- the working tree is clean (official runs, CLAUDE.md 8),
- the document names the SHA256 of the frozen config, and the config file on disk has that SHA256.
The document must contain a line ``config_sha256: <64 hex>`` (and may name several configs on
separate lines, each ``config_sha256: <hex>  <path>``).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Union

from .hashing import sha256_file

PathLike = Union[str, Path]
_LINE = re.compile(r"config_sha256:\s*([0-9a-f]{64})\s+(\S+)")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


def declared_hashes(doc_text: str) -> dict:
    return {path: digest for digest, path in _LINE.findall(doc_text)}


def check_preregistration(repo: PathLike, doc: PathLike, config: PathLike, require_clean: bool = True) -> str:
    """Return the config SHA256 if every condition holds; raise RuntimeError otherwise."""
    repo, doc, config = Path(repo), Path(doc), Path(config)
    rel_doc = doc.resolve().relative_to(repo.resolve()).as_posix()
    rel_cfg = config.resolve().relative_to(repo.resolve()).as_posix()
    if not _git(repo, "ls-files", rel_doc).strip():
        raise RuntimeError(f"{rel_doc} is not committed")
    if _git(repo, "status", "--porcelain", "--", rel_doc, rel_cfg).strip():
        raise RuntimeError("pre-registration document or config differs from the commit")
    if require_clean and _git(repo, "status", "--porcelain", "--untracked-files=no").strip():
        raise RuntimeError("working tree is dirty; test runs need a clean commit")
    declared = declared_hashes(doc.read_text(encoding="utf-8"))
    if rel_cfg not in declared:
        raise RuntimeError(f"{rel_doc} does not declare a SHA256 for {rel_cfg}")
    actual = sha256_file(config)
    if declared[rel_cfg] != actual:
        raise RuntimeError(f"{rel_cfg}: SHA256 {actual} != declared {declared[rel_cfg]}")
    return actual

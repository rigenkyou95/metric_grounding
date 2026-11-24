"""SHA256 helpers used for provenance (checkpoints, inputs, frame lists, masks)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Union

PathLike = Union[str, Path]

DEFAULT_CHUNK_BYTES = 1 << 20  # 1 MiB


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: PathLike, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> str:
    """Return the hex SHA256 digest of a file, read in chunks."""
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_bytes), b""):
            h.update(block)
    return h.hexdigest()


def sha256_lines(items: Iterable[str]) -> str:
    """Hash an ordered list of strings (e.g. a frame list).

    Canonical form: each item followed by a single ``\\n``, encoded as UTF-8.
    Order matters; items must not contain newlines.
    """
    parts = []
    for item in items:
        if "\n" in item or "\r" in item:
            raise ValueError(f"item contains a newline: {item!r}")
        parts.append(item + "\n")
    return sha256_bytes("".join(parts).encode("utf-8"))

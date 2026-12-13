"""Byte index of the DDAD train+val tar from HTTP Range reads of the member headers only.

The tar stores each scene's directories contiguously (checked 2026-12-12 on its first 20 MB and
last 30 MB). An exact member list lets a later step download only the byte ranges of the kept
directories (plan option C', E3-DDAD). Only 512-byte headers (and GNU long-name / pax data) are
read; member data is never fetched here.

The archive is split into ``n_chunks`` parts; each part's walk starts at the first header found at
or after the part's nominal start, and stops at the next part's first header. Walks run in parallel.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from metric_grounding.data.ddad_fetch import BLOCK, _pax_path, padded, parse_header

Fetch = Callable[[int, int], bytes]   # (start, length) -> bytes; may return fewer bytes at the end


@dataclass(frozen=True)
class Entry:
    header_offset: int    # first header block of the member (incl. long-name headers)
    data_offset: int
    size: int
    typeflag: str
    name: str


def _valid_header(block: bytes, name_prefix: str) -> bool:
    if len(block) != BLOCK or block[257:262] != b"ustar":
        return False
    try:
        hdr = parse_header(block)
    except (ValueError, UnicodeDecodeError):
        return False
    return hdr is not None and (hdr.name.startswith(name_prefix) or hdr.typeflag in (b"L", b"x", b"g"))


def find_header(fetch: Fetch, start: int, total: int, name_prefix: str, window: int = 1 << 16) -> int | None:
    """First 512-aligned offset >= start that holds a valid tar header, or None before ``total``."""
    pos = (start + BLOCK - 1) // BLOCK * BLOCK
    while pos < total:
        buf = fetch(pos, window)
        for k in range(0, len(buf) - BLOCK + 1, BLOCK):
            if _valid_header(buf[k:k + BLOCK], name_prefix):
                return pos + k
        if len(buf) < window:
            return None
        pos += window
    return None


def walk(fetch: Fetch, start: int, stop: int | None) -> tuple[list[Entry], int, bool]:
    """Walk headers from ``start`` until offset ``stop`` (exclusive) or the end-of-archive block.

    Returns (entries, offset where the walk ended, reached_end_of_archive).
    """
    entries: list[Entry] = []
    pos = start
    long_name: str | None = None
    member_start = pos
    while stop is None or pos < stop:
        block = fetch(pos, BLOCK)
        hdr = parse_header(block)
        if hdr is None:
            return entries, pos, True
        data_off = pos + BLOCK
        if hdr.typeflag in (b"L", b"x"):
            data = fetch(data_off, hdr.size)
            long_name = data.split(b"\0", 1)[0].decode("utf-8") if hdr.typeflag == b"L" else _pax_path(data)
            pos = data_off + padded(hdr.size)
            continue
        if hdr.typeflag == b"g":
            pos = data_off + padded(hdr.size)
            member_start = pos
            continue
        entries.append(Entry(member_start, data_off, hdr.size, hdr.typeflag.decode(), long_name or hdr.name))
        long_name = None
        pos = data_off + padded(hdr.size)
        member_start = pos
    return entries, pos, False


def build_index(fetch_factory: Callable[[], Fetch], total: int, n_chunks: int = 32,
                name_prefix: str = "ddad_train_val", workers: int = 16,
                log: Callable[[str], None] = print) -> list[Entry]:
    """Exact member list of the archive. ``fetch_factory`` gives one fetcher per worker thread."""
    nominal = [total * i // n_chunks for i in range(n_chunks)]

    def first(i: int) -> int | None:
        return 0 if i == 0 else find_header(fetch_factory(), nominal[i], total, name_prefix)

    with ThreadPoolExecutor(workers) as ex:
        starts = list(ex.map(first, range(n_chunks)))
    starts = sorted({s for s in starts if s is not None})
    log(f"chunk starts: {len(starts)}")

    def run(i: int):
        stop = starts[i + 1] if i + 1 < len(starts) else None
        return walk(fetch_factory(), starts[i], stop)

    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(run, range(len(starts))))
    entries: list[Entry] = []
    for i, (ents, end, eoa) in enumerate(results):
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        if nxt is not None and end != nxt:
            raise RuntimeError(f"chunk {i} ended at {end}, next chunk starts at {nxt}")
        if nxt is None and not eoa:
            raise RuntimeError("last chunk did not reach the end-of-archive block")
        entries.extend(ents)
    return entries


def write_index(entries: list[Entry], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["header_offset", "data_offset", "size", "typeflag", "name"])
        for e in entries:
            w.writerow([e.header_offset, e.data_offset, e.size, e.typeflag, e.name])


def read_index(path: Path) -> list[Entry]:
    with path.open(newline="", encoding="utf-8") as f:
        return [Entry(int(r["header_offset"]), int(r["data_offset"]), int(r["size"]), r["typeflag"], r["name"])
                for r in csv.DictReader(f)]

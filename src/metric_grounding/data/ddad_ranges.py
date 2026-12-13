"""Download selected members of the DDAD tar by HTTP Range requests (E3-DDAD option C', D-A21 addendum).

Uses the header index of ``ddad_index.py``. Kept members of the selected scenes are grouped into
runs of byte-contiguous members (each scene stores ``rgb/CAMERA_01``, ``point_cloud/LIDAR``,
``calibration`` and the scene JSON contiguously), and each run is fetched with one Range request
and split into files. Resumable: a member whose file exists with the indexed size is not fetched
again; a run is fetched from its first missing member.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import BinaryIO, Callable, Iterable

from metric_grounding.data.ddad_fetch import keep_member, padded, safe_target
from metric_grounding.data.ddad_index import Entry

Opener = Callable[[int, int], BinaryIO]   # (start, end_inclusive) -> readable stream


def scene_of(name: str) -> str | None:
    parts = name.split("/")
    return parts[1] if len(parts) > 2 else None


def select(entries: Iterable[Entry], scenes: set[str]) -> list[Entry]:
    """Regular-file members of the given scenes that the filter keeps, in archive order."""
    return [e for e in entries if e.typeflag in ("0", "\0", "") and scene_of(e.name) in scenes
            and keep_member(e.name)]


def contiguous_runs(entries: list[Entry], all_entries: list[Entry]) -> list[list[Entry]]:
    """Group selected members into runs with no unselected member between them."""
    pos = {e.header_offset: i for i, e in enumerate(all_entries)}
    runs: list[list[Entry]] = []
    last = None
    for e in entries:
        i = pos[e.header_offset]
        if runs and (i == last + 1 or _only_dirs_between(all_entries, last, i)):
            runs[-1].append(e)
        else:
            runs.append([e])
        last = i
    return runs


def _only_dirs_between(all_entries: list[Entry], a: int | None, b: int) -> bool:
    if a is None or b <= a:
        return False
    return all(all_entries[k].typeflag == "5" for k in range(a + 1, b))


def missing(run: list[Entry], root: Path) -> list[Entry]:
    out = []
    for e in run:
        p = safe_target(root, e.name)
        if not (p.exists() and p.stat().st_size == e.size):
            out.append(e)
    return out


def fetch_run(run: list[Entry], root: Path, opener: Opener) -> int:
    """Fetch the run from its first missing member to its last member; returns bytes written."""
    todo = missing(run, root)
    if not todo:
        return 0
    first = run.index(todo[0])
    sub = run[first:]
    start = sub[0].data_offset
    end = sub[-1].data_offset + sub[-1].size - 1
    stream = opener(start, end)
    pos, written = start, 0
    for e in sub:
        _skip(stream, e.data_offset - pos)
        target = safe_target(root, e.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        remaining = e.size
        with part.open("wb") as f:
            while remaining:
                chunk = stream.read(min(remaining, 8 << 20))
                if not chunk:
                    raise EOFError(f"stream ended inside {e.name}")
                f.write(chunk)
                remaining -= len(chunk)
        os.replace(part, target)
        written += e.size
        pos = e.data_offset + e.size
    return written


def _skip(stream: BinaryIO, n: int) -> None:
    while n > 0:
        chunk = stream.read(min(n, 8 << 20))
        if not chunk:
            raise EOFError("stream ended while skipping")
        n -= len(chunk)


def fetch_all(runs: list[list[Entry]], root: Path, opener: Opener, workers: int = 4,
              retries: int = 10, log: Callable[[str], None] = print,
              sleep: Callable[[float], None] | None = None) -> int:
    import time
    sleep = sleep or time.sleep

    def one(run):
        for attempt in range(retries + 1):
            try:
                return fetch_run(run, root, opener)
            except (OSError, EOFError) as exc:
                if attempt == retries:
                    raise
                log(f"!! {run[0].name}: {exc!r}; retry {attempt + 1}")
                sleep(min(300, 5 * 2 ** attempt))

    total = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one, r): r for r in runs}
        for k, fut in enumerate(as_completed(futs), 1):
            total += fut.result()
            r = futs[fut]
            log(f"run {k}/{len(runs)} done ({r[0].name.rsplit('/', 1)[0]}, {len(r)} files); "
                f"session {total / 1e9:.2f} GB")
    return total


def padded_end(e: Entry) -> int:
    return e.data_offset + padded(e.size)

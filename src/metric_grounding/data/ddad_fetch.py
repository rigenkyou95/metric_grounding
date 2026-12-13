"""Resumable, filtering extraction of the DDAD train+val tar streamed over HTTP (E3-DDAD, D-A21.1).

The 275 GB tar is never stored. Members are read one by one from the HTTP stream; only members
accepted by :func:`keep_member` are written to disk. After every member, the byte offset of the
next header is saved, so an interrupted run restarts with an HTTP Range request at that offset.

Only regular files, directories and the GNU long-name / pax extended headers are supported;
any other member type stops the run (it would mean the layout differs from what was checked).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Iterator

BLOCK = 512

# Cameras other than the front camera are skipped (plan Section 3: CAMERA_01 only).
_OTHER_CAMERA = re.compile(r"(^|/)CAMERA_0[2-9](/|$)")


def keep_member(name: str) -> bool:
    """True if a tar member path is kept: everything except data of cameras other than CAMERA_01."""
    return _OTHER_CAMERA.search(name) is None


@dataclass
class Header:
    name: str
    size: int
    typeflag: bytes


def _parse_octal(field: bytes) -> int:
    text = field.replace(b"\0", b" ").strip()
    return int(text, 8) if text else 0


def parse_header(block: bytes) -> Header | None:
    """Parse one 512-byte ustar header. Returns None for an all-zero block (end of archive)."""
    if len(block) != BLOCK:
        raise ValueError(f"header block has {len(block)} bytes")
    if block == b"\0" * BLOCK:
        return None
    stored = _parse_octal(block[148:156])
    check = sum(block[:148]) + 8 * 32 + sum(block[156:])
    if stored != check:
        raise ValueError("tar header checksum mismatch")
    name = block[0:100].split(b"\0", 1)[0].decode("utf-8")
    prefix = block[345:500].split(b"\0", 1)[0].decode("utf-8") if block[257:262] == b"ustar" else ""
    if prefix:
        name = prefix + "/" + name
    return Header(name=name, size=_parse_octal(block[124:136]), typeflag=block[156:157] or b"0")


def padded(size: int) -> int:
    return (size + BLOCK - 1) // BLOCK * BLOCK


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        chunk = stream.read(min(n - got, 8 << 20))
        if not chunk:
            raise EOFError(f"stream ended after {got} of {n} bytes")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _pax_path(data: bytes) -> str | None:
    for rec in data.decode("utf-8").splitlines():
        _, _, kv = rec.partition(" ")
        key, _, value = kv.partition("=")
        if key == "path":
            return value
    return None


@dataclass
class Member:
    name: str
    size: int
    typeflag: bytes
    header_offset: int      # offset of the first header block of this member (incl. long-name headers)
    data_offset: int


def iter_members(stream: BinaryIO, start_offset: int) -> Iterator[tuple[Member, BinaryIO]]:
    """Yield (member, stream) for each member, starting at a header boundary ``start_offset``.

    The caller must consume exactly ``padded(member.size)`` bytes of data from ``stream``
    (via :func:`copy_member` or :func:`skip_member`) before taking the next item.
    """
    offset = start_offset
    long_name: str | None = None
    member_start = offset
    while True:
        block = _read_exact(stream, BLOCK)
        hdr = parse_header(block)
        if hdr is None:
            return
        offset += BLOCK
        if hdr.typeflag in (b"L", b"x"):
            data = _read_exact(stream, padded(hdr.size))[: hdr.size]
            offset += padded(hdr.size)
            long_name = data.split(b"\0", 1)[0].decode("utf-8") if hdr.typeflag == b"L" else _pax_path(data)
            continue
        if hdr.typeflag == b"g":
            _read_exact(stream, padded(hdr.size))
            offset += padded(hdr.size)
            member_start = offset
            continue
        if hdr.typeflag not in (b"0", b"\0", b"5"):
            raise ValueError(f"unsupported tar member type {hdr.typeflag!r} for {hdr.name}")
        name = long_name or hdr.name
        long_name = None
        yield Member(name, hdr.size, hdr.typeflag, member_start, offset), stream
        offset += padded(hdr.size)
        member_start = offset


def copy_member(stream: BinaryIO, member: Member, target: Path) -> None:
    """Write the member's data to ``target`` atomically (``.part`` then rename)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    remaining = member.size
    with part.open("wb") as f:
        while remaining:
            chunk = stream.read(min(remaining, 8 << 20))
            if not chunk:
                raise EOFError(f"stream ended inside {member.name}")
            f.write(chunk)
            remaining -= len(chunk)
    _read_exact(stream, padded(member.size) - member.size)
    os.replace(part, target)


def skip_member(stream: BinaryIO, member: Member) -> None:
    remaining = padded(member.size)
    while remaining:
        chunk = stream.read(min(remaining, 8 << 20))
        if not chunk:
            raise EOFError(f"stream ended inside {member.name}")
        remaining -= len(chunk)


class HashingReader:
    """File-like wrapper that feeds every byte read into an MD5 (whole-file md5 on an uninterrupted run)."""

    def __init__(self, raw: BinaryIO):
        self.raw = raw
        self.md5 = hashlib.md5()
        self.count = 0

    def read(self, n: int = -1) -> bytes:
        data = self.raw.read(n)
        self.md5.update(data)
        self.count += len(data)
        return data


def safe_target(root: Path, name: str) -> Path:
    """Map a member name to a path under root; refuse absolute paths and '..'."""
    parts = Path(name).parts
    if Path(name).is_absolute() or ".." in parts:
        raise ValueError(f"unsafe member path: {name}")
    return root.joinpath(*parts)


def load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"next_offset": 0, "segments": [], "kept": 0, "kept_bytes": 0, "skipped": 0, "done": False}


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def open_range(url: str, start: int, timeout: float = 60.0) -> BinaryIO:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    resp = urllib.request.urlopen(req, timeout=timeout)
    if start and resp.status != 206:
        raise RuntimeError(f"server ignored the Range request (status {resp.status})")
    return resp


def run_fetch(url: str, out_root: Path, state_path: Path, log: Callable[[str], None],
              opener: Callable[[str, int], BinaryIO] = open_range,
              max_retries: int = 20, state_every: int = 1) -> dict:
    """Stream the tar from ``url`` and extract kept members under ``out_root``; resumable."""
    state = load_state(state_path)
    if state.get("done"):
        log("state says done; nothing to do")
        return state
    retries = 0
    while True:
        start = state["next_offset"]
        seg = {"start": start, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        state["segments"].append(seg)
        save_state(state_path, state)
        log(f"== segment from offset {start}")
        try:
            reader = HashingReader(opener(url, start))
            n = 0
            for member, stream in iter_members(reader, start):
                if member.typeflag == b"5":
                    skip_member(stream, member)
                elif keep_member(member.name):
                    copy_member(stream, member, safe_target(out_root, member.name))
                    state["kept"] += 1
                    state["kept_bytes"] += member.size
                else:
                    skip_member(stream, member)
                    state["skipped"] += 1
                state["next_offset"] = member.data_offset + padded(member.size)
                n += 1
                if n % state_every == 0:
                    seg["end"] = state["next_offset"]
                    save_state(state_path, state)
                if n % 2000 == 0:
                    log(f"offset {state['next_offset']} kept {state['kept']} ({state['kept_bytes'] / 1e9:.1f} GB) "
                        f"skipped {state['skipped']} last {member.name}")
            while reader.read(8 << 20):     # trailing zero blocks / padding: hash the whole file
                pass
            seg["end"] = state["next_offset"]
            seg["md5_from_start"] = reader.md5.hexdigest()
            seg["bytes_read"] = reader.count
            state["done"] = True
            save_state(state_path, state)
            log(f"== end of archive; kept {state['kept']} files, {state['kept_bytes']} bytes")
            return state
        except (OSError, EOFError, RuntimeError) as exc:  # network errors; resume at last header
            retries += 1
            seg["error"] = repr(exc)
            save_state(state_path, state)
            log(f"!! {exc!r}; retry {retries}/{max_retries} from {state['next_offset']}")
            if retries > max_retries:
                raise
            time.sleep(min(300, 10 * 2 ** min(retries, 5)))

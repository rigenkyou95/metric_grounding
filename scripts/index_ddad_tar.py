"""Build the exact member index of DDAD.tar from Range reads of its headers (E3-DDAD option C').

Reads only header blocks (a few tens of MB in total), never member data. Output:
``<ddad_root>/ddad_tar_index.csv`` and a summary per scene / directory group in the log.

Usage:
    python scripts/index_ddad_tar.py [--chunks 64] [--workers 16]
"""

from __future__ import annotations

import argparse
import collections
import http.client
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.data.ddad_index import build_index, write_index  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402


def make_factory(url: str):
    u = urlparse(url)
    local = threading.local()

    def factory():
        def fetch(start: int, length: int) -> bytes:
            for attempt in range(8):
                try:
                    conn = getattr(local, "conn", None)
                    if conn is None:
                        conn = local.conn = http.client.HTTPSConnection(u.netloc, timeout=60)
                    conn.request("GET", u.path, headers={"Range": f"bytes={start}-{start + length - 1}"})
                    resp = conn.getresponse()
                    body = resp.read()
                    if resp.status not in (200, 206):
                        raise OSError(f"HTTP {resp.status}")
                    return body
                except (OSError, http.client.HTTPException):
                    local.conn = None
                    time.sleep(min(60, 2 ** attempt))
            raise OSError(f"range {start}+{length} failed after retries")
        return fetch

    return factory


def group_key(name: str) -> str:
    parts = name.split("/")
    if len(parts) <= 2:
        return name
    if parts[2] in ("rgb", "point_cloud") and len(parts) >= 4:
        return "/".join(parts[1:4])
    return "/".join(parts[1:3]) if parts[2] != parts[-1] else parts[1] + "/<scene json>"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunks", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    cfg = load_yaml(REPO / "configs" / "paths.yaml")["e3_ddad"]
    root = Path(cfg["ddad_root"])
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    entries = build_index(make_factory(cfg["tar_url"]), int(cfg["tar_bytes"]), n_chunks=args.chunks,
                          workers=args.workers)
    out = root / "ddad_tar_index.csv"
    write_index(entries, out)
    groups = collections.OrderedDict()
    for e in entries:
        g = groups.setdefault(group_key(e.name), [0, 0])
        g[0] += 1
        g[1] += e.size
    types = collections.Counter(e.typeflag for e in entries)
    print(f"members {len(entries)}, types {dict(types)}, groups {len(groups)}, {time.time() - t0:.0f} s -> {out}")
    for k, (n, b) in list(groups.items())[:30]:
        print(f"  {k}: {n} files, {b / 1e6:.1f} MB")
    print("  ...")
    tops = [e.name for e in entries if e.name.count("/") <= 1]
    print("top-level members:", tops[:20])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

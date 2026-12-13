"""Download the E3-DDAD scenes (front camera, LiDAR, calibration, scene JSON) by HTTP Range requests.

Option C' (D-A21 addendum, 2026-12-12): only the test (val) and development scenes listed in
``configs/datasets/ddad_e3_scenes.yaml``, from the header index ``ddad_tar_index.csv``
(``scripts/index_ddad_tar.py``). Resumable: run the same command again after an interruption.
Data acquisition only. Writes ``<ddad_root>/fetch_ranges.log`` and, when complete,
``<ddad_root>/fetch_ranges_done.json`` (file count and bytes per scene, SHA256 of index and list).

Usage:
    python scripts/fetch_ddad_ranges.py [--workers 4] [--min-free-gb 150]
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.data.ddad_index import read_index  # noqa: E402
from metric_grounding.data.ddad_ranges import contiguous_runs, fetch_all, missing, scene_of, select  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-free-gb", type=float, default=150.0)
    a = ap.parse_args()
    cfg = load_yaml(REPO / "configs" / "paths.yaml")["e3_ddad"]
    root = Path(cfg["ddad_root"])
    url = cfg["tar_url"]
    log_path = root / "fetch_ranges.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    scenes_cfg = load_yaml(REPO / "configs" / "datasets" / "ddad_e3_scenes.yaml")
    scenes = set(scenes_cfg["test"]) | set(scenes_cfg["development"])
    index_path = root / "ddad_tar_index.csv"
    entries = read_index(index_path)
    sel = select(entries, scenes)
    runs = contiguous_runs(sel, entries)
    need = sum(e.size for r in runs for e in missing(r, root))
    free = shutil.disk_usage(root).free / 1e9
    log(f"== start: {len(scenes)} scenes, {len(sel)} files, {sum(e.size for e in sel) / 1e9:.1f} GB selected, "
        f"{need / 1e9:.1f} GB missing, {len(runs)} runs, free {free:.0f} GB")
    if free - need / 1e9 < a.min_free_gb:
        log("!! not enough free space; stop")
        return 2

    def opener(start: int, end: int):
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        resp = urllib.request.urlopen(req, timeout=120)
        if resp.status != 206:
            raise OSError(f"HTTP {resp.status} for a Range request")
        return resp

    t0 = time.time()
    got = fetch_all(runs, root, opener, workers=a.workers, log=log)
    left = [e.name for r in runs for e in missing(r, root)]
    log(f"== fetched {got / 1e9:.2f} GB in {time.time() - t0:.0f} s; missing after run: {len(left)}")
    if left:
        return 1
    per_scene = collections.defaultdict(lambda: [0, 0])
    for e in sel:
        per_scene[scene_of(e.name)][0] += 1
        per_scene[scene_of(e.name)][1] += e.size
    done = {"index_sha256": sha256_file(index_path),
            "scene_list_sha256": sha256_file(REPO / "configs" / "datasets" / "ddad_e3_scenes.yaml"),
            "files": len(sel), "bytes": sum(e.size for e in sel),
            "per_scene": {k: {"files": v[0], "bytes": v[1]} for k, v in sorted(per_scene.items())},
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (root / "fetch_ranges_done.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    log("== all done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

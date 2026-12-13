"""Stream DDAD.tar (train+val) and keep only front-camera data, LiDAR, calibration and scene JSON.

E3-DDAD data step D3, option A (docs/e3/e3_ddad_plan.md, decision D-A21.1). Resumable: run the
same command again after an interruption. Data acquisition only; nothing here reads or evaluates
depth. The whole-file md5 is checked only when the run finished in one segment from offset 0.

Usage:
    python scripts/fetch_ddad.py [--min-free-gb 200]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.data.ddad_fetch import run_fetch  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-free-gb", type=float, default=200.0)
    args = ap.parse_args()

    cfg = load_yaml(REPO / "configs" / "paths.yaml")["e3_ddad"]
    root = Path(cfg["ddad_root"])
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "fetch_state.json"
    log_path = root / "fetch.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    free_gb = shutil.disk_usage(root).free / 1e9
    log(f"== start; free {free_gb:.0f} GB on {root.anchor}; url {cfg['tar_url']}")
    if free_gb < args.min_free_gb:
        log(f"!! free space below {args.min_free_gb} GB; stop")
        return 2

    state = run_fetch(cfg["tar_url"], root, state_path, log)
    segs = state["segments"]
    if len(segs) == 1 and segs[0]["start"] == 0 and "md5_from_start" in segs[0]:
        ok = segs[0]["md5_from_start"] == cfg["tar_md5"] and segs[0]["bytes_read"] == cfg["tar_bytes"]
        state["md5_check"] = "pass" if ok else "FAIL"
    else:
        state["md5_check"] = "not available (interrupted run); per-file checks needed"
    (root / "fetch_state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    log(f"== all done; md5 check: {state['md5_check']}")
    return 0 if state["md5_check"] != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())

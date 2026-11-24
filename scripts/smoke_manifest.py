"""Smoke test: create a run directory and write a manifest (no data, no models run).

Usage (from the repository root):
    python scripts/smoke_manifest.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.utils.config import load_yaml, dump_yaml  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             make_run_dir, write_manifest)


def main() -> int:
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    protocol = load_yaml(REPO / "configs" / "protocols" / "iet_kitti_v1.yaml")
    config = {"paths": paths, "protocol": protocol}
    run_dir = make_run_dir(REPO / paths["outputs_root"], "smoke_manifest")
    manifest = build_manifest(run_name="smoke_manifest", argv=sys.argv, config=config,
                              repo_root=REPO, checkpoints=paths["weights"], seed=None)
    dump_yaml(config, run_dir / "config.yaml")
    write_manifest(run_dir, finalize_manifest(manifest))
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

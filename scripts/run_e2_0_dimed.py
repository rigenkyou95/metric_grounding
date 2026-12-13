"""E2-0a: run the DIMED / MoGe official KITTI evaluation (arXiv 2611.20518 Table F.2) for the
model evaluations listed in ``configs/experiments/e2_0_dimed_repro.yaml``.

Run with the ``mg-dimed`` interpreter (``configs/paths.yaml`` -> ``e2_0.python``). Each model
evaluation calls the authors' unmodified ``eval/scripts/eval_depth.py`` (DIMED commit pinned in
the config) in a subprocess, with ``--only KITTI``; MoGe's loader / metrics come from the pinned
upstream MoGe clone (``MOGE_ROOT``), the benchmark from ``DATA_ROOT``. External repositories must be
at the pinned commit and clean; the benchmark zip and the weights are hashed into the manifest.

Usage:
    E:/venvs/mg-dimed/Scripts/python.exe scripts/run_e2_0_dimed.py [--only moge2,moge2_withK] [--name e2_0_dimed_repro]

Output: outputs/<YYYYMMDD-HHMMSS>_<name>/
    manifest.json, config.yaml, run.log, <run>/samples/KITTI.jsonl, <run>/results.json, <run>.log
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_file, sha256_lines  # noqa: E402
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest,  # noqa: E402
                                             git_state, make_run_dir, write_manifest)

CONFIG = REPO / "configs" / "experiments" / "e2_0_dimed_repro.yaml"


def model_args(x: dict, paths: dict) -> list:
    """Weight / code paths for one DIMED adapter (the run.sh arguments, with our local paths)."""
    adapter = x["adapter"]
    w = {k: str((REPO / v).resolve()) for k, v in paths["fm_weights"].items()}
    e = paths["e2_0"]
    if adapter == "moge":
        return ["--pretrained", w["moge2_vitl"]]
    if adapter == "unidepth_v2":
        return ["--pretrained", w["unidepth_v2_vitl"], "--repo", e["unidepth_repo"]]
    if adapter == "depth_pro":
        return ["--pretrained", w["depth_pro"], "--repo", e["depth_pro_repo"]]
    if adapter == "da_v2_metric":   # our copy of MoGe's adapter (scripts/e2_0_adapters), descriptive row
        return ["--checkpoint", w["dav2_metric_vkitti_vits"],
                "--repo", str(REPO / "third_party" / "Depth-Anything-V2")]
    if adapter == "e1_wrappers":    # our E1 wrappers (scripts/e2_0_adapters/e1_wrappers.py), descriptive rows
        return ["--weights", w[x["weights_key"]]]
    raise ValueError(f"unknown adapter {adapter!r}")


def adapter_path(x: dict) -> str:
    """DIMED adapter (eval/baselines/<adapter>.py) unless the entry names one in this repository."""
    return str(REPO / x["adapter_path"]) if x.get("adapter_path") else f"baselines/{x['adapter']}.py"


def check_repo(path: str, commit: str) -> dict:
    st = git_state(path)
    if st["commit"] != commit or st["dirty"] is not False:
        raise SystemExit(f"{path}: expected clean checkout of {commit}, got {st}")
    return st


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=None, help="comma-separated subset of evaluation run names")
    ap.add_argument("--name", default="e2_0_dimed_repro")
    ap.add_argument("--config", default=str(CONFIG),
                    help="experiment config (default: E2-0 KITTI; E3D-0 uses e3d0_dimed_ddad.yaml)")
    a = ap.parse_args()

    cfg = load_yaml(a.config)
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    e = paths["e2_0"]
    src = cfg["sources"]
    evals = cfg["evaluations"]
    if a.only:
        keep = a.only.split(",")
        unknown = set(keep) - {x["run"] for x in evals}
        if unknown:
            raise SystemExit(f"unknown runs {sorted(unknown)}")
        evals = [x for x in evals if x["run"] in keep]

    repos = {"dimed": check_repo(e["dimed_repo"], src["dimed_commit"]),
             "moge": check_repo(e["moge_repo"], src["moge_commit"]),
             "unidepth": check_repo(e["unidepth_repo"], src["unidepth_commit"]),
             "ml-depth-pro": check_repo(e["depth_pro_repo"], src["depth_pro_commit"])}
    dataset = src.get("dataset", "KITTI")                     # MoGe benchmark name (E2-0: KITTI)
    zip_path = src["moge_eval_dataset"].get("local_zip", e["moge_eval_kitti_zip"])
    zip_sha = sha256_file(zip_path)
    if zip_sha != src["moge_eval_dataset"]["sha256"]:
        raise SystemExit(f"{dataset}.zip sha256 {zip_sha} != config")
    kitti = Path(e["moge_eval_data_root"]) / "eval" / dataset
    frames = (kitti / ".index.txt").read_text(encoding="utf-8").split()
    if len(frames) != src["n_images"]:
        raise SystemExit(f"{len(frames)} images in .index.txt, expected {src['n_images']}")

    run_dir = make_run_dir(REPO / paths["outputs_root"], a.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    log = logging.getLogger("e2_0")
    dump_yaml(cfg, run_dir / "config.yaml")
    ckpts = {k: REPO / paths["fm_weights"][v] for k, v in cfg["weights"].items()}
    adapters = {x["adapter_path"]: sha256_file(REPO / x["adapter_path"]) for x in evals if x.get("adapter_path")}
    ckpts = {k: (p / "model.safetensors" if p.is_dir() else p) for k, p in ckpts.items()}
    manifest = build_manifest(
        run_name=a.name, argv=sys.argv, config=cfg, repo_root=REPO, checkpoints=ckpts,
        frame_list=frames,
        extra={"external_repos": repos, "kitti_zip_sha256": zip_sha,
               "index_txt_sha256": sha256_file(kitti / ".index.txt"),
               "evaluations_run": [x["run"] for x in evals], "local_adapters_sha256": adapters})
    write_manifest(run_dir, manifest, filename="manifest.start.json")

    dimed_eval = Path(e["dimed_repo"]) / "eval"
    env = dict(os.environ, MOGE_ROOT=e["moge_repo"], DATA_ROOT=e["moge_eval_data_root"],
               CUDA_VISIBLE_DEVICES="0")
    status = "completed"
    for x in evals:
        cmd = [sys.executable, "scripts/eval_depth.py",
               "--baseline", adapter_path(x),
               "--config", "configs/metric_depth_only.json", "--only", dataset,
               "--output_dir", str(run_dir / x["run"])]
        if x["with_k"]:
            cmd.append("--with_intrinsics")
        cmd += list(x["args"]) + model_args(x, paths)
        log.info("== %s: %s", x["run"], " ".join(cmd))
        t0 = time.time()
        with open(run_dir / f"{x['run']}.log", "w", encoding="utf-8") as f:
            rc = subprocess.run(cmd, cwd=dimed_eval, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        log.info("== %s: exit %d, %.0f s", x["run"], rc, time.time() - t0)
        if rc != 0:
            status = "failed"
            break
    manifest["outputs_sha256"] = {
        str(p.relative_to(run_dir)).replace("\\", "/"): sha256_file(p)
        for p in sorted(run_dir.glob("*/samples/*.jsonl")) + sorted(run_dir.glob("*/results.json"))}
    write_manifest(run_dir, finalize_manifest(manifest, status))
    log.info("all done (%s) %s", status, run_dir)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())

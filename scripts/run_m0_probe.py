"""M0-b probe stage: fit on two rigs, score the third (plan docs/m/m0_plan.md v2, Section 5.4; CPU).

1. Fit (this process, evaluation side): labels and profiles of the two TRAINING rigs only.
2. Score (workers under the GT guard): profiles and cached tokens of the target rig with the fixed models. The label run
   of the target is never opened by either part; the evaluation entry point reads it later.
Needs the committed pre-registration and a clean working tree.

Output: outputs/<time>_m0_probe_<target>/ models/{G,T}.npz, fit_summary.csv, scores/<scene>.npz.

Usage (mg-ff3d): python scripts/run_m0_probe.py --target ddad --profiles outputs/<kitti> outputs/<ddad> outputs/<av2>
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import numpy as np  # noqa: E402  (before run_m0_profiles: its one-thread BLAS limit is for the workers only)

from metric_grounding.alpha0.common import read_csv, write_csv  # noqa: E402
from metric_grounding.data.alpha0_guard import alpha0_guard_lists  # noqa: E402
from metric_grounding.geometry.polar_profile import Sector  # noqa: E402
from metric_grounding.utils.config import load_yaml  # noqa: E402
from metric_grounding.utils.hashing import sha256_lines  # noqa: E402
from metric_grounding.utils.pinned_runs import StageRun, check_file, pinned_run, stage_run, tree_digest  # noqa: E402
from metric_grounding.utils.prereg import check_preregistration  # noqa: E402
from metric_grounding.verify import m0_method as mm  # noqa: E402
from run_m0_profiles import CONFIG, PREREG, guard_state, init_guard  # noqa: E402

RIGS = ("kitti", "ddad", "av2")
GROUPS = ("G", "T")
# metric_grounding.eval is imported inside fit() only: the scoring workers import this file and must stay free of it.


def label_run(repo, M, rig, inputs):
    """Pinned label run of one rig, all files checked; ``{scene: rows}`` of its frame table."""
    spec = M["inputs"]["labels"][rig]
    d = pinned_run(repo, spec, inputs)
    check_file(d / "labels_per_frame.csv", spec["csv_sha256"], inputs)
    dig, h = tree_digest(d / "profiles")
    if dig != spec["profiles_digest"]:
        raise SystemExit(f"{d}: label profiles differ from the pinned digest")
    inputs.update(h)
    M0 = load_yaml(d / "config.yaml")["config"]
    bad = [k for k in M["label_keys"] if M0[k] != M[k]]
    if bad:
        raise SystemExit(f"{d}: label settings changed since the label run: {bad}")
    rows = {}
    for r in read_csv(d / "labels_per_frame.csv"):
        rows.setdefault(r["group"], []).append(r)
    return d, rows


def load_npz(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def fit(repo, M, train, profiles, run):
    from metric_grounding.eval import m0_fit as mf
    from metric_grounding.eval import m0_rows as mr

    sec, S = Sector(**M["sector"]), {}
    for rig in train:
        d, rows = label_run(repo, M, rig, run.inputs)
        x = [mr.build_scene(g, load_npz(d / "profiles" / f"{g}.npz"), rows[g],
                            load_npz(profiles[rig] / "profiles" / f"{g}.npz"), M["pool"]) for g in rows]
        S[rig] = [s for s in x if s is not None]
        run.log.info("%s: %d of %d scenes in the pool", rig, len(S[rig]), len(rows))
    D = mf.build_table(S, lambda rig, g: load_npz(profiles[rig] / "profiles" / f"{g}.npz")["fit_rows"],
                       lambda rig, g: np.load(profiles[rig] / "strips" / f"{g}.npy", mmap_mode="r"), M["probe"] | M["cells"], sec,
                       float(M["risk"]["alpha"]), int(M["seed"]))
    run.log.info("%d bins (%d fit), %d cells", len(D["G"]), D["n_fit"], len(D["cells"]["row"]))
    info = []
    for g in GROUPS:
        model, x = mf.fit_group(D, g, M["probe"], sec)
        np.savez(run.dir / "models" / f"{g}.npz", **model)
        info += x
        run.log.info("group %s fitted", g)
    write_csv(run.dir / "fit_summary.csv", info)
    run.extra |= {"train_lambda": D["lam"], "scene_split": D["split"]}


def score(job):
    """Scores of one target scene, under the GT guard."""
    M, g = job["cfg"], job["group"]
    sec, patch = Sector(**M["sector"]), int(M["method"]["patch_px"])
    P = load_npz(Path(job["profiles"]) / "profiles" / f"{g}.npz")
    models = {k: load_npz(Path(job["run_dir"]) / "models" / f"{k}.npz") for k in GROUPS}
    tok = np.load(Path(job["cache"]) / "tokens" / f"{g}.npy", mmap_mode="r")
    idx = mm.sample_frames(len(tok), int(M["frames"]["max_per_scene"]))
    if len(idx) != len(P["frame"]):
        raise RuntimeError(f"{g}: profiles hold {len(P['frame'])} frames, tokens give {len(idx)}")
    G, out = mm.geo_features(P, sec), {k: [] for k in ("p_G", "cell_G", "p_T", "cell_T")}
    for j, i in enumerate(idx):
        T = mm.frame_strips(np.asarray(tok[i]), mm.intr_dict(P["intr"][j]), sec, patch)
        for k in GROUPS:
            s = mm.score_bins(models[k], G[j], T if k == "T" else None)
            out[f"p_{k}"].append(s["p"])
            out[f"cell_{k}"].append(s["cell_base"])
    np.savez(Path(job["run_dir"]) / "scores" / f"{g}.npz", frame=P["frame"], **{k: np.stack(v) for k, v in out.items()})
    return g, [f"{g}/{x}" for x in P["frame"]], *guard_state()


def profile_runs(M, sha, dirs, inputs):
    """{rig: run directory} of the three method runs, each checked against this config."""
    out = {}
    for d in dirs:
        rc = stage_run(d, "m0_profiles", sha, inputs, ("profiles", "strips"))
        out[rc["rig"]] = Path(d).resolve()
    if sorted(out) != sorted(RIGS):
        raise SystemExit(f"need one profile run per rig, got {sorted(out)}")
    return out


def main(argv=None, repo: Path = REPO) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", required=True, choices=RIGS)
    ap.add_argument("--profiles", nargs=3, required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    sha = check_preregistration(repo, repo / PREREG, repo / CONFIG)
    M, paths, inputs = load_yaml(repo / CONFIG), load_yaml(repo / "configs" / "paths.yaml"), {}
    profiles = profile_runs(M, sha, [repo / x for x in a.profiles], inputs)
    cache = pinned_run(repo, M["inputs"]["cache"][a.target], inputs)
    train, out_root = [r for r in RIGS if r != a.target], repo / paths["outputs_root"]
    rc = {"stage": "m0_probe", "target": a.target, "train": train, "config_file": CONFIG, "config_sha256": sha,
          "profile_runs": {k: str(v) for k, v in profiles.items()}, "cache_run": str(cache)}
    with StageRun(repo, out_root, f"m0_probe_{a.target}", rc, inputs, int(M["seed"]), sys.argv) as run:
        for d in ("models", "scores"):
            (run.dir / d).mkdir()
        fit(repo, M, train, profiles, run)
        target_labels = str((repo / M["inputs"]["labels"][a.target]["run"]).resolve())
        if any(p.startswith(target_labels) for p in inputs):
            raise RuntimeError("the label run of the target rig was opened")
        dirs, files = alpha0_guard_lists(paths, out_root, [run.dir, cache, profiles[a.target]])
        jobs = [{"group": p.stem, "cfg": M, "profiles": str(profiles[a.target]), "cache": str(cache),
                 "run_dir": str(run.dir)} for p in sorted((profiles[a.target] / "profiles").glob("*.npz"))]
        frames, blocked, leaked = [], [], False
        with ProcessPoolExecutor(a.workers, initializer=init_guard, initargs=(dirs, files)) as ex:
            for g, fr, bl, ev in ex.map(score, jobs):
                frames, blocked, leaked = frames + fr, blocked + bl, leaked or ev
        run.extra |= {"frames": len(frames), "frames_sha256": sha256_lines(frames),
                      "gt_guard": {"blocked": blocked, "eval_imported": leaked}}
        if blocked or leaked:
            raise RuntimeError(f"guard: blocked={blocked[:3]} eval={leaked}")
        run.digest("models")
        run.digest("scores")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

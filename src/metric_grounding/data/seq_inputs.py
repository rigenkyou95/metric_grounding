"""Helpers for the sequence-input stage (Blueprint A, T6; ``scripts/run_seq_inputs.py``).

The sequence-input stage runs the L3 candidate chain of Phase 0 / E1 (TwinLiteNet++ masks,
DA V2 vits relative depth, the legacy geometry candidate M0 and its anchors) on every frame of
the drives of protocol ``kitti_seq_v1``. This module holds the parts that do not need a GPU,
so that they can be unit-tested:

- reading and verifying the frozen frame-list TSV of the protocol;
- choosing the frames of a run (all frames of a drive, or its Eigen-697 frames);
- the free-disk-space check that every GPU stage runs before it starts (D-A7);
- the paths a method entry point must forbid with ``utils.gt_guard.GroundTruthGuard``;
- byte-level comparison of two candidate runs on a set of frames (the T6 acceptance check
  against the E1-5 candidate run).

Nothing here opens LiDAR, OXTS or ground-truth files.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from metric_grounding.data.sequences import ground_truth_dirs, protocol_drives
from metric_grounding.utils.hashing import sha256_file

PathLike = Union[str, Path]

FRAME_MODES = ("all", "eigen697")

# Measured on the E1-5 official candidate run (outputs/20261208-120834_clean_e1_candidates_
# eigen_l3): 1,308,525,077 bytes for 697 frames = 1.877 MB per frame (DA V2 float32 raw output
# 1.86 MB, compressed masks, candidate and anchor CSVs). Rounded up for the estimate.
BYTES_PER_FRAME_ESTIMATE = 2_000_000


# ---------------------------------------------------------------- frame list

def read_frame_list_tsv(path: PathLike) -> List[Dict[str, str]]:
    """Rows of ``kitti_seq_v1_drives.tsv`` (``scripts/make_seq_frame_lists.py``) as dicts."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def verify_frame_list_file(path: PathLike, expected_sha256: str) -> None:
    """Raise if the TSV's SHA256 differs from the one frozen in the protocol."""
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise RuntimeError(f"frame list {path} has SHA256 {digest}, protocol says "
                           f"{expected_sha256}")


def select_drives(protocol: Mapping, split: str,
                  subset: Optional[Sequence[str]] = None) -> List[str]:
    """Drives of ``split`` in protocol order; ``subset`` (if given) must lie in the split."""
    drives = protocol_drives(protocol, split)
    if subset:
        missing = sorted(set(subset) - set(drives))
        if missing:
            raise ValueError(f"drives not in split {split!r}: {missing}")
        drives = [d for d in drives if d in set(subset)]
    return drives


def check_drive_frames(drive: str, frames: Sequence[str], frames_sha256: str,
                       tsv_row: Mapping[str, str]) -> None:
    """Raise unless the listed frames match the frozen TSV row of the drive."""
    if tsv_row["drive"] != drive:
        raise ValueError(f"TSV row is for {tsv_row['drive']}, not {drive}")
    if tsv_row["status"] != "ok":
        raise RuntimeError(f"{drive}: frame list status is {tsv_row['status']!r}")
    if int(tsv_row["n_frames"]) != len(frames):
        raise RuntimeError(f"{drive}: {len(frames)} frames on disk, TSV says "
                           f"{tsv_row['n_frames']}")
    if tsv_row["frames_sha256"] != frames_sha256:
        raise RuntimeError(f"{drive}: frame list hash {frames_sha256} differs from the TSV")


def frames_for_drive(all_frames: Sequence[str], mode: str,
                     eigen_frames: Optional[Iterable[str]] = None) -> List[str]:
    """Frames to process for one drive.

    ``all``: every frame (sorted, as listed by ``data.sequences.list_drive_frames``).
    ``eigen697``: the drive's frames of the Eigen test split, in frame order; each must exist
    on disk and the drive must have at least one.
    """
    if mode == "all":
        return list(all_frames)
    if mode != "eigen697":
        raise ValueError(f"unknown frame mode {mode!r} (have {FRAME_MODES})")
    wanted = sorted(set(eigen_frames or ()))
    if not wanted:
        raise ValueError("eigen697 mode: the drive has no Eigen test frame")
    missing = sorted(set(wanted) - set(all_frames))
    if missing:
        raise RuntimeError(f"Eigen frames missing on disk: {missing[:5]}")
    return wanted


# ---------------------------------------------------------------- disk space

def required_bytes(n_frames: int, margin_bytes: int,
                   per_frame: int = BYTES_PER_FRAME_ESTIMATE) -> int:
    """Estimated bytes a run of ``n_frames`` writes, plus a safety margin."""
    if n_frames < 0 or margin_bytes < 0 or per_frame <= 0:
        raise ValueError("n_frames and margin must be >= 0, per_frame > 0")
    return int(n_frames) * int(per_frame) + int(margin_bytes)


def check_free_space(path: PathLike, needed: int, free: Optional[int] = None) -> int:
    """Return the free bytes at ``path``; raise ``OSError`` if fewer than ``needed``.

    ``free`` overrides the measured value (tests).
    """
    if free is None:
        free = shutil.disk_usage(Path(path)).free
    if free < needed:
        raise OSError(f"not enough free disk space at {path}: {free / 1e9:.1f} GB free, "
                      f"{needed / 1e9:.1f} GB needed")
    return int(free)


# ---------------------------------------------------------------- GT guard paths

def method_guard_paths(paths: Mapping, protocol: Mapping, outputs_root: PathLike,
                       keep: Iterable[PathLike] = ()) -> Tuple[List[Path], List[Path]]:
    """(forbidden_dirs, forbidden_files) for a method entry point of ``kitti_seq_v1``.

    - Velodyne and OXTS of every drive of every split of the protocol;
    - every legacy result, cached GT, cached relative depth and cached metric-model output
      (so DA V2 must be re-inferred and nothing can be copied from the legacy project);
    - monodepth2's ``gt_depths.npz``;
    - every entry already present in ``outputs_root`` except those in ``keep`` (the run's
      own directory): no earlier run, LiDAR-derived or not, can be read.
    """
    root = paths["kitti_raw_root"]
    dirs: List[Path] = []
    for split in protocol["splits"]:
        for d in protocol_drives(protocol, split):
            dirs += ground_truth_dirs(root, d, include_oxts=True)
    legacy = paths["legacy"]
    dirs += [Path(legacy["cached_gt_depth"]), Path(legacy["cached_relative_depth"]),
             Path(legacy["reference_primary"])]
    dirs += [Path(p) for p in legacy["reference_secondary"].values()]
    dirs += [Path(p) for p in legacy["cached_dav2_metric"].values()]
    dirs += [Path(p) for p in paths.get("legacy_fm_predictions", {}).values()]
    keep_set = {Path(k).resolve() for k in keep}
    files: List[Path] = [Path(paths["monodepth2"]["eigen_gt_depths"])]
    out_root = Path(outputs_root)
    if out_root.is_dir():
        for p in sorted(out_root.iterdir()):
            if p.resolve() in keep_set:
                continue
            (dirs if p.is_dir() else files).append(p)
    return dirs, files


# ---------------------------------------------------------------- run comparison

def read_csv_rows(path: PathLike) -> Tuple[List[str], List[Dict[str, str]]]:
    """(header, rows) of a CSV file; values stay strings, exactly as written."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def rows_by_frame(rows: Iterable[Mapping[str, str]]) -> Dict[str, List[Dict[str, str]]]:
    """Group CSV rows by their ``frame`` column, keeping the row order within a frame."""
    out: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        out.setdefault(r["frame"], []).append(dict(r))
    return out


def npz_arrays_equal(a: PathLike, b: PathLike) -> bool:
    """Same keys, and for every key the same dtype, shape and bytes."""
    with np.load(a, allow_pickle=False) as za, np.load(b, allow_pickle=False) as zb:
        if sorted(za.files) != sorted(zb.files):
            return False
        for k in za.files:
            x, y = za[k], zb[k]
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                return False
    return True


def npy_arrays_equal(a: PathLike, b: PathLike) -> bool:
    """Same dtype, shape and bytes (NaN payloads included)."""
    x = np.load(a, allow_pickle=False)
    y = np.load(b, allow_pickle=False)
    return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


def compare_frame(ref_dir: Path, run_dir: Path, frame: str,
                  ref_cand: Mapping[str, List[Dict[str, str]]],
                  run_cand: Mapping[str, List[Dict[str, str]]],
                  ref_anchors: Mapping[str, List[Dict[str, str]]],
                  run_anchors: Mapping[str, List[Dict[str, str]]],
                  hashes: Dict[str, str]) -> Dict[str, object]:
    """Compare one frame of two candidate runs (drive directories ``ref_dir`` / ``run_dir``).

    Files compared byte for byte (SHA256): ``depth_rel/<frame>.npy`` and
    ``masks/<frame>.npz``; arrays compared as well, so a container difference is told apart
    from a data difference. CSV rows compared as the strings written. ``hashes`` collects the
    SHA256 of every file read.
    """
    rec: Dict[str, object] = {"frame": frame}
    for kind, rel, arr_eq in (("depth", f"depth_rel/{frame}.npy", npy_arrays_equal),
                              ("mask", f"masks/{frame}.npz", npz_arrays_equal)):
        a, b = ref_dir / rel, run_dir / rel
        if not b.is_file():
            rec[f"{kind}_file_equal"] = False
            rec[f"{kind}_array_equal"] = False
            continue
        ha, hb = sha256_file(a), sha256_file(b)
        hashes[str(a)], hashes[str(b)] = ha, hb
        rec[f"{kind}_file_equal"] = ha == hb
        rec[f"{kind}_array_equal"] = True if ha == hb else arr_eq(a, b)
    rec["candidate_row_equal"] = frame in run_cand and ref_cand.get(frame) == run_cand[frame]
    ra, rb = ref_anchors.get(frame, []), run_anchors.get(frame, [])
    rec["anchors_ref"] = len(ra)
    rec["anchors_run"] = len(rb)
    rec["anchors_equal"] = ra == rb
    rec["all_equal"] = all(bool(rec[k]) for k in (
        "depth_file_equal", "mask_file_equal", "candidate_row_equal", "anchors_equal"))
    return rec

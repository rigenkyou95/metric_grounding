"""Port fidelity for the evaluation code, and a replay of the Phase 0 reference evaluation.

1. Bit-for-bit comparison with the legacy evaluator functions (``eigen_crop_mask``,
   ``make_valid_mask``, ``compute_metrics``) and with the reference ``metrics`` function of
   the controlled reproduction. Functions are extracted with ``ast`` after a SHA256 check;
   nothing else in those files is executed.
2. Evaluation replay: for every frame of the primary reference
   (reproducibility_verified/{0005,0009}/paired_per_frame.csv), rebuild the common mask and
   the per-frame metrics from the cached inputs and the reference ``s_geo``. This checks the
   evaluation stage only (the candidate stage is checked in Phase 0 step 5).

Skipped when the legacy repository is not available on this machine.
"""

import ast
import csv
import os
import unittest
from pathlib import Path

import numpy as np

from metric_grounding.eval.crops import crop_mask
from metric_grounding.eval.metrics import (common_valid_mask, compute_metrics,
                                           evaluate_paired_frame, mean_over_frames,
                                           positive_valid_mask)
from metric_grounding.geometry.alignment import scaled_depth_from_raw
from metric_grounding.utils.config import load_yaml
from metric_grounding.utils.hashing import sha256_file

REPO = Path(__file__).resolve().parents[1]
EVAL_SHA256 = "083ff7515dc2b9517cb97fec5258c199baafc0bd5da7cc67be9d270f663a2a70"
REPRO_SHA256 = "8a604575b88a3fa7fcc9f63724d289475ae8433b8ce9ed7e7c1adec4b09908d6"
L1_TOL = 1e-9  # protocol acceptance.l1_metric_tolerance

# Revised IET manuscript, Table 3, geometry candidate (AbsRel and delta1 in %, RMSE in m).
TABLE3 = {
    "2011_09_26_drive_0005_sync": {"frames": 146, "AbsRel": 13.63, "RMSE": 6.00, "delta1": 86.51},
    "2011_09_26_drive_0009_sync": {"frames": 443, "AbsRel": 12.28, "RMSE": 6.28, "delta1": 88.66},
}


def _paths():
    cfg = load_yaml(REPO / "configs" / "paths.yaml")["legacy"]
    root = os.environ.get("MG_LEGACY_ROOT")
    if root:  # remap every legacy path onto the overriding root
        old = cfg["repo_root"]
        cfg = {k: (v.replace(old, root) if isinstance(v, str) else
                   {kk: vv.replace(old, root) for kk, vv in v.items()} if isinstance(v, dict)
                   else v) for k, v in cfg.items()}
    return cfg


def _extract(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names), "expected functions not found"
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


P = _paths()
EVAL_FILE = Path(P["repo_root"]) / "scripts" / "kitti" / "eval_kitti_geometry_anchor.py"
REPRO_FILE = Path(P["reference_primary"]) / "controlled_reproduction.py"
AVAILABLE = EVAL_FILE.is_file() and REPRO_FILE.is_file()


@unittest.skipUnless(AVAILABLE, "legacy repository not available")
class TestEvalLegacyEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert sha256_file(EVAL_FILE) == EVAL_SHA256, "legacy evaluator changed"
        assert sha256_file(REPRO_FILE) == REPRO_SHA256, "reference script changed"
        import typing
        ns = {"np": np, "Dict": typing.Dict}
        cls.L = _extract(EVAL_FILE, ["eigen_crop_mask", "make_valid_mask", "compute_metrics"], ns)
        cls.R = _extract(REPRO_FILE, ["metrics"], {"np": np})

    def test_crop_equals_legacy(self):
        for h, w in [(375, 1242), (370, 1224), (374, 1238), (376, 1241), (10, 17)]:
            np.testing.assert_array_equal(crop_mask(h, w, "garg"), self.L["eigen_crop_mask"](h, w))

    def test_valid_mask_equals_legacy(self):
        rng = np.random.default_rng(3)
        for _ in range(10):
            gt = rng.uniform(-5, 100, size=(375, 1242))
            gt[rng.random(gt.shape) < 0.5] = 0.0
            gt[rng.random(gt.shape) < 0.01] = np.nan
            pred = rng.uniform(-1, 90, size=gt.shape)
            pred[rng.random(gt.shape) < 0.01] = np.inf
            old = self.L["make_valid_mask"](gt, pred, 1.0, 80.0, True)
            new = common_valid_mask(gt, [positive_valid_mask(pred, 1e-8)], crop="garg")
            np.testing.assert_array_equal(new, old)

    def test_metrics_equal_legacy_and_reference(self):
        rng = np.random.default_rng(4)
        for _ in range(20):
            n = int(rng.integers(50, 5000))
            gt = rng.uniform(1.0001, 79.999, size=n)
            pred = gt * rng.lognormal(0, 0.3, size=n)
            pred[rng.random(n) < 0.05] = rng.uniform(0.1, 200)  # exercise clipping
            new = compute_metrics(gt, pred)
            self.assertEqual(new, self.L["compute_metrics"](gt, pred, 1.0, 80.0))
            ref = self.R["metrics"](gt, pred)
            for k in ("AbsRel", "RMSE", "delta1"):
                self.assertEqual(new[k], ref[k])


@unittest.skipUnless(AVAILABLE, "legacy repository not available")
class TestReferenceEvaluationReplay(unittest.TestCase):
    """Rebuild reproducibility_verified/*/paired_per_frame.csv from cached inputs."""

    def _replay(self, seq):
        short = seq.split("_")[4]  # 2011_09_26_drive_0005_sync -> 0005
        ref_csv = Path(P["reference_primary"]) / short / "paired_per_frame.csv"
        with open(ref_csv, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        gt_dir = Path(P["cached_gt_depth"]) / seq / "npy"
        raw_dir = Path(P["cached_relative_depth"]) / seq / "npy"
        met_dir = Path(P["cached_dav2_metric"][seq])
        worst = 0.0
        outs = []
        for row in rows:
            stem = row["frame"]
            gt = np.load(gt_dir / f"{stem}.npy", allow_pickle=False).astype(np.float64)
            raw = np.load(raw_dir / f"{stem}.npy", allow_pickle=False).astype(np.float64)
            met = np.load(met_dir / f"{stem}_raw_depth_meter.npy",
                          allow_pickle=False).astype(np.float64)
            mask = common_valid_mask(gt, [positive_valid_mask(raw, 1e-6),
                                          positive_valid_mask(met, 1e-8)], crop="garg")
            s_geo = float(row["s_geo"])
            out = evaluate_paired_frame(gt, {"m1": scaled_depth_from_raw(raw, s_geo),
                                             "metric": met}, mask)
            self.assertEqual(out["common_pixels"], int(row["common_pixels"]), stem)
            self.assertEqual(out["mask_sha256"], row["mask_sha256"], stem)
            for k in ("m1_AbsRel", "m1_RMSE", "m1_delta1",
                      "metric_AbsRel", "metric_RMSE", "metric_delta1"):
                d = abs(out[k] - float(row[k]))
                worst = max(worst, d)
                self.assertLessEqual(d, L1_TOL, f"{stem} {k}: {out[k]} vs {row[k]}")
            outs.append(out)
        return outs, worst

    def _check_table3(self, seq, outs):
        """Sequence means of the replayed candidate, rounded to 2 decimals, equal Table 3."""
        target = TABLE3[seq]
        self.assertEqual(len(outs), target["frames"])
        means = mean_over_frames(outs, ["m1_AbsRel", "m1_RMSE", "m1_delta1"])
        got = {"AbsRel": round(100.0 * means["m1_AbsRel"], 2),
               "RMSE": round(means["m1_RMSE"], 2),
               "delta1": round(100.0 * means["m1_delta1"], 2)}
        for k in ("AbsRel", "RMSE", "delta1"):
            self.assertEqual(got[k], target[k], f"{seq} {k}: unrounded {means}")
        return means

    def test_0005(self):
        seq = "2011_09_26_drive_0005_sync"
        outs, worst = self._replay(seq)
        means = self._check_table3(seq, outs)
        print(f"\n[replay 0005] frames={len(outs)} max_abs_metric_diff={worst:.3e} means={means}")

    def test_0009(self):
        seq = "2011_09_26_drive_0009_sync"
        outs, worst = self._replay(seq)
        means = self._check_table3(seq, outs)
        print(f"\n[replay 0009] frames={len(outs)} max_abs_metric_diff={worst:.3e} means={means}")


if __name__ == "__main__":
    unittest.main()

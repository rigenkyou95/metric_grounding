# Phase 0 acceptance report

Date: 2026-12-04. Code: commit `244d06f` for L1/L2/L3 and `de011a0` for the GT
regeneration (clean working tree, `dirty: false` in every manifest below). Environment: `D:\venvs\mg-repro` (Python 3.10.11, torch 2.2.2+cu121,
CUDA 12.1, cuDNN 8801, numpy 1.26.4, opencv-python-headless 4.11.0.86), NVIDIA GeForce
RTX 4070, driver 621.40. Test suite: 117 passed.

Protocol: `configs/protocols/iet_kitti_v1.yaml`; evaluation protocol `legacy_paired`
(Eigen-style evaluation with the **Garg crop**, GT `legacy_v1`, clip [1, 80] m).
Reference: legacy `outputs/kitti/revision_2026/reproducibility_verified/` (CLAUDE.md 3.3).

## Verdict

| Level | Inputs re-computed here | Criterion (CLAUDE.md 7) | Result |
|---|---|---|---|
| L1 | none (stored masks, cached DA V2 npy, cached GT) | per-frame `s_geo`, validity, `mask_sha256` identical; metrics within 1e-9 | **PASSED** (0 differences, max metric diff 0.0) |
| L2 | segmentation (TwinLiteNet++) | identical valid-frame sets; AbsRel within ±0.1 pp | **PASSED** (masks bitwise identical, 0 pixels differ; AbsRel diff 0.0 pp) |
| L3 | segmentation + DA V2 (vits) | report max abs diff vs cached npy; AbsRel within ±0.1 pp | **PASSED** (max abs depth diff 0.0 over 601 frames; AbsRel diff 0.0 pp) |
| GT | `legacy_v1` LiDAR projection | regenerated GT bitwise identical to cached npy | **PASSED** (597 of 597 frames bitwise identical, same frame sets: 0005 = 154, 0009 = 443); also covered by `tests/test_lidar_legacy.py` |

At every level the full chain is bitwise identical to the reference: candidate CSVs and
paired CSVs show zero differences, not just differences within tolerance.

## Run records

| Level | Candidates | Evaluation | Comparison |
|---|---|---|---|
| L1 | `outputs/20261204-101834_candidates_l1` | `outputs/20261204-101843_eval_l1` | `outputs/20261204-101906_compare_l1` |
| L2 | `outputs/20261204-101909_candidates_l2` | `outputs/20261204-101941_eval_l2` | `outputs/20261204-101957_compare_l2` |
| L3 | `outputs/20261204-102002_candidates_l3` | `outputs/20261204-102152_eval_l3` | `outputs/20261204-102218_compare_l3` |

GT regeneration: `outputs/20261204-105555_gt_legacy_v1` (`scripts/regen_gt_legacy_v1.py`,
commit `de011a0`; per-frame `gt_compare.csv`, `report.json`; regenerated npy stored there,
frame list of 597 frames SHA256 `3cfdf02f…44b8`).

Candidate frame list (601 frames: 0005 = 154, 0009 = 447) SHA256 `3ae13d03…3930`.
Checkpoint SHA256s recorded in the L3 manifest match CLAUDE.md 3.4
(road `2f447455…`, lane `333e2e79…`, DA V2 vits `715fade1…`).
In all candidate runs the GT guard recorded no blocked open attempts and the evaluation
package was not imported.

## Results (identical at L1, L2 and L3)

| Sequence | Paired frames | Method | AbsRel | RMSE (m) | δ1 |
|---|---|---|---|---|---|
| 0005 | 146 | geometry candidate (m1) | 13.633 % | 5.9997 | 86.506 % |
| 0005 | 146 | DA V2 Metric (cached) | 11.659 % | 5.0400 | 85.006 % |
| 0009 | 443 | geometry candidate (m1) | 12.279 % | 6.2808 | 88.660 % |
| 0009 | 443 | DA V2 Metric (cached) | 11.504 % | 5.4566 | 87.524 % |

Rounded m1 values equal revised IET Table 3 (0005: 13.63 %, 6.00 m, 86.51 %;
0009: 12.28 %, 6.28 m, 88.66 %). 0009 has 447 valid candidates but GT for only 443 frames.

## Facts established along the way

- The legacy working tree (post-review code) is the version that produced the revised
  paper's numbers; the last legacy git commit is pre-review (CLAUDE.md 3.1).
- The cached DA V2 relative-depth npy were produced with the vits checkpoint
  `715fade1…` (all 601 frames re-inferred, max abs diff 0.0).
- OpenCV must be opencv-python-headless 4.11.0.86 for bitwise-identical masks.
- Cached DA V2 npy contain many `raw == 0` pixels; the `legacy_paired` mask
  (`raw > 1e-6`) excludes them.

## Gaps and caveats

- DA V2 Metric predictions are cached only; their generation script and command are
  missing (CLAUDE.md 3.4). They are a reproduced baseline, not a re-computed one.
- Reproduction is shown on one machine and one GPU/driver; bitwise identity on other
  hardware is not claimed.
- Not part of Phase 0: the temporal state machine, the `monodepth2` GT projection, the
  `standard_eigen` evaluation protocol, and whether 0005/0009 are in the Eigen test split.

# T3 results: sequence protocol, GT cache, O2 oracle road plane

Status: **official**. Clean re-run at commit c3837aa (manifests `dirty: false`); every
output is byte-identical to the preliminary dirty-tree runs named below (GT npz SHA256 of
all 35 drives, O2 `per_frame.csv` / `per_frame_roadmask.csv`, diagnostic `result.json`).
Official records:
- GT cache, test + dev: `outputs/20261208-171014_clean_gt_cache`
- O2 test (with road-mask variant): `outputs/20261208-172458_clean_oracle_plane_test`
- O2 dev: `outputs/20261208-173747_clean_oracle_plane_dev` (validation not applicable:
  `all_dates_pass: null`)
- O2 vs E1-6b diagnostic: `outputs/20261208-174015_diag_o2_vs_e1`

The protocol `kitti_seq_v1` was frozen on 2026-12-08, after the dev drives were hashed
(Section 6). Labels: [verified] = checked here; [diagnostic] = analysis not declared
before the run; [hypothesis] = not tested.

## 1. Data layer and protocol

- New modules with tests: `data/sequences.py` (frame lists, timestamps, causal pairs, GT-guard
  directories, split helpers), `data/oxts.py` (evaluation / `odo_*` only: speed, travelled
  distance), `data/gt_cache.py` (sparse LiDAR maps), `eval/oracle_plane.py` (O2).
  `pytest tests/test_sequences_oxts.py tests/test_gt_cache.py tests/test_oracle_plane.py`:
  27 passed.
- Protocol draft `configs/protocols/kitti_seq_v1.yaml`. Test split: 28 Eigen-test drives,
  18,894 frames, 18,890 with Velodyne (0009: 447 / 443) [verified, matches plan Section 1].
- Dev split rule (fixed before any data was seen): 0005 plus, per date, the Eigen-train
  drive(s) with >= 150 frames and the smallest archive (two for 09_26). The user approved the
  download of 0011, 0095 (09_26), 0001 (09_28), 0026 (09_29), 0020 (09_30) and 0042 (10_03),
  11.76 GB by HTTP HEAD, on 2026-12-08.

## 2. GT cache [verified]

Run `outputs/20261208-145332_gt_cache_test` (test split) and the smoke run
`outputs/20261208-145301_gt_cache_smoke` (0005, 0009):
- 18,890 test frames cached in both projections (monodepth2, legacy_v1), 5.5 GB, sparse
  round trip checked bitwise per frame;
- monodepth2 maps bitwise equal to monodepth2's `gt_depths.npz` on all 697 Eigen frames;
- legacy_v1 maps bitwise equal to the legacy cache on 0009 (443) and 0005 (154).

## 3. O2 `oracle_frame_plane`

Run `outputs/20261208-145444_oracle_plane_test`. Constants (protocol `oracle_plane`) and the
validation tolerance (per-date median pitch within 0.2 deg and H within 0.03 m of the E1-6b
`oracle_date` fit) were declared before the run.

- Coverage: 18,706 of 18,890 frames `ok` (99.0 %); failures: 117 refined plane out of range,
  41 too few ROI points, 20 too few inliers, 6 no admissible hypothesis.
- Over all ok frames: pitch median 0.53 deg (p5 -0.73, p95 1.71); roll median 0.80 deg
  (p5 -1.33, p95 2.83); H median 1.662 m (p5 1.572, p95 1.783); inlier RMS 2.7 cm; formal
  pitch std 0.004 deg (formal only: it ignores correlated LiDAR errors).

**Validation against E1-6b: failed on all five dates** [verified]:

| Date | O2 pitch | E1-6b pitch | diff | O2 H | E1-6b H | diff |
|---|---|---|---|---|---|---|
| 09_26 | -0.20 | -0.04 | -0.16 | 1.653 | 1.704 | -0.051 |
| 09_28 | 1.23 | 1.77 | -0.54 | 1.683 | 1.793 | -0.111 |
| 09_29 | 1.14 | 0.83 | +0.31 | 1.681 | 1.695 | -0.014 |
| 09_30 | 1.05 | 1.10 | -0.05 | 1.657 | 1.691 | -0.034 |
| 10_03 | 0.72 | 0.43 | +0.29 | 1.672 | 1.628 | +0.044 |

(O2 = median over the date's Eigen-697 frames; degrees and metres.)

Secondary variant `o2_roadmask` (only LiDAR points in the E1-5 TwinLiteNet++ road masks,
649 / 697 frames ok) differs from the mask-free O2 by a median of 0.004 deg pitch
(median |diff| 0.023 deg) and 0.8 mm H (median |diff| 5.9 mm), and fails the same check.
So the gap is **not** caused by non-road points in the mask-free ROI.

## 4. Why O2 and E1-6b differ [diagnostic]

Run `outputs/20261208-150852_diag_o2_vs_e1` (`scripts/diag_o2_vs_e1_extrinsics.py`).

- The E1-6b estimator fits a **zero-roll** line `1/Z = c0 + c1 t` (t = (y - c_y)/f_y). On
  synthetic exact plane points (pitch 1 deg, H 1.65 m, |X| <= 4 m) it is unbiased at
  roll 0, but at roll 1 deg it returns pitch 1.02 / H 1.658 for Z in 8-40 m and
  **pitch 1.42 / H 1.722 for Z in 8-12 m** (1.54 / 1.744 with 2 cm noise). O2 finds a
  per-date median roll of 0.3-1.2 deg, and 60 % of the E1 anchors lie at 8-12 m (F3).
- On the **same E1 anchors**, a 3-D plane fit gives (pitch / H): 09_26 -0.30 / 1.635 vs the
  E1 line -0.04 / 1.704; 09_28 0.92 / 1.616 vs 1.77 / 1.793; 09_29 0.97 / 1.706 vs
  0.83 / 1.695; 09_30 1.15 / 1.660 vs 1.10 / 1.691; 10_03 0.35 / 1.597 vs 0.43 / 1.628.
  On the same O2 inlier points, the E1 line again gives higher H than the 3-D plane on every
  date (by 0.03-0.05 m).
- So part of the gap is the estimator, which shows the biases above. The rest (09_29, 10_03)
  comes from the region: a central band at mostly 8-12 m against a 4 m corridor at 8-40 m.
  Pooled per-date 3-D fits also move by 0.1 deg with the trimming rule, so per-date
  comparisons are only good to roughly that level. [hypothesis: road curvature or slope,
  as F4]
- O2 gives H between 1.65 and 1.68 m on every date. The E1-6b fits spread from 1.63 to
  1.79 m (F2). [hypothesis: part of the F2 spread is an artefact of the zero-roll line fit]

## 5. Consequences (open; for the user to decide)

- F1 / F2 and the O1 levels (E1-6b) are used as the HA1a / HA4a reference (0.0646 = 50 % of
  the M0 -> O1-date gap). O1 rests on the zero-roll estimator above.
- No constant of O2 was changed after the result, and the failed check is reported as
  failed.

## 6. Development drives (downloaded 2026-12-08) [verified]

- Six archives downloaded, size-checked, zip-tested and extracted
  (`outputs/downloads_dev_20261208/downloads.tsv`, with SHA256 values). Frame counts:
  0011 233, 0095 268, 09_28_0001 106, 09_29_0026 158, 09_30_0020 1104, 10_03_0042 1170.
  With 0005, the dev set has 3,193 frames, all with Velodyne.
- Frame lists: `configs/protocols/kitti_seq_v1_drives.tsv` (SHA256 `0d8322be…961e`).
  The protocol `kitti_seq_v1` is now **frozen**.
- GT cache: `outputs/20261208-161018_gt_cache_dev` (3,193 frames; legacy_v1 of 0005 bitwise
  equal to the legacy cache).
- O2: `outputs/20261208-161228_oracle_plane_dev`, 3,184 / 3,193 frames ok. Its
  `validation.json` says `all_dates_pass: true`, but no dev frame is in Eigen-697, so the
  check did not apply. The script now writes `null` in that case.
- OXTS, evaluation side, descriptive: median speed per drive is 0.0 (09_29_0026, 85 % of
  frames below 2 m/s), 2.3 (0011, 49 % below 2 m/s), 4.0, 4.2, 9.0, 11.6 and 23.8 m/s
  (10_03_0042, highway speed). The share of frames with |yaw rate| > 0.1 rad/s goes up to
  85 % (0005). So the dev set already has stops, turns and high speed; the longer 10_03_0034
  is not needed for these conditions.

## 7. Decision

2026-12-08, user: the failed O2 validation is reported as failed ("未通过结论如实报告").
No O2 constant is changed. The handling of O1 in T5 (extra 3-D-plane sensitivity row,
HA thresholds) is not decided here.

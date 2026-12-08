# T6 results: sequence inputs for all frames

Status: **preliminary** (dirty tree, base ce9b1f5). The official full runs on test and
development drives follow on a clean commit (Section 4); nothing in Section 4 has been run yet.
Labels: [verified] = checked in a run listed here; [estimate] = computed from measured numbers,
not yet observed; [plan] = not run.

Plan: `docs/blueprint_a_plan.md` Section 8, T6 ("`run_seq_inputs.py` run on test + dev drives;
bitwise equal to E1-5 on the 697 frames"). Protocol: `configs/protocols/kitti_seq_v1.yaml`
(frozen, T3), which inherits the candidate protocol `iet_kitti_v1`.

## 1. What the stage does

`scripts/run_seq_inputs.py` runs the L3 candidate chain of Phase 0 / E1 on every image_02 frame
of the protocol's drives. It reuses `build_segmenter`, `build_depth_model` and `run_sequence` of
`scripts/run_candidates.py` unchanged (that file's SHA256 is recorded in every run's
`config.yaml`), so per frame it writes exactly what E1-5 wrote:
- `masks/<frame>.npz`: TwinLiteNet++ road and lane masks;
- `depth_rel/<frame>.npy`: DA V2 vits raw relative output, float32 (D-A7);
- `candidate_per_frame.csv` and `anchors.csv`: the legacy geometry candidate M0 and its anchors
  (H 1.65 m, pitch 0, 8–40 m, min 8 ratios, eps 1e-8). On KITTI this M0 is also the scale
  candidate of M1 `hold_legacy_v1_kitti` (D-A12a).

Checks done before the GPU stage starts:
- the protocol and the candidate protocol are `frozen`; the frame-list TSV's SHA256 equals the
  one frozen in the protocol;
- for every drive, the frames on disk match the TSV row (count and `sha256_lines` hash). In mode
  `all`, frames without a Velodyne scan are processed too (methods run through them, CLAUDE.md
  6.1); Velodyne presence is never looked up;
- free disk space ≥ estimate (2.0 MB × frames) + 10 GB margin, checked again before each drive
  (D-A7).

GT guard (`data/seq_inputs.method_guard_paths`): Velodyne and OXTS of all 35 protocol drives,
every legacy result and cache (cached DA V2 depth included, so DA V2 must be re-inferred),
monodepth2 `gt_depths.npz`, and **every entry already present in `outputs/`** (no earlier run,
LiDAR-derived or not, can be read). Evaluation code cannot be imported.

`scripts/compare_seq_inputs.py` compares a sequence-input run with a reference candidate run on
the reference's frames: SHA256 of each `.npy` and `.npz` file, array contents when a hash
differs, the M0 CSV row as written strings, and the frame's anchor rows in order. Both runs must
be completed and use the same checkpoint hashes. Exit code 0 only if every frame is equal.

Tests: `tests/test_seq_inputs.py` (13 tests: frozen TSV, drive and frame selection, disk check,
guard paths with a subprocess blocking check, single-bit and CSV differences detected).
Full suite: 271 passed, 5 skipped.

## 2. Preliminary runs [verified]

| Run | Mode | Frames | Result |
|---|---|---|---|
| `outputs/20261208-201354_seq_inputs_eigen697` | test, `eigen697` | 697 (28 drives) | 697 valid M0; GT guard: no blocked access, eval not imported; 1,308,535,001 bytes; 134.5 s wall |
| `outputs/20261208-201615_compare_seq_inputs_eigen697` | check vs E1-5 `20261208-120834_clean_e1_candidates_eigen_l3` | 697 | **passed: 697 / 697 frames equal** on all four items (depth file, mask file, M0 row, anchors); anchors 126,052 = 126,052; CSV headers equal |
| `outputs/20261208-201707_seq_inputs_smoke_0009` | test, `all`, 0009 only | 447 (incl. the 4 without Velodyne) | 447 valid M0; GT guard clean |
| `outputs/20261208-201922_compare_seq_inputs_smoke_0009` | check vs Phase 0 L3 `20261204-102002_candidates_l3`, 0009, `--no-anchors` | 447 | passed: 447 / 447 equal (depth file, mask file, M0 row). Phase 0 L3 predates `anchors.csv`, so anchors are not compared |
| `outputs/20261208-201642_seq_inputs_smoke_dev` | dev, `all`, 2011_09_28_drive_0001 | 106 | 106 valid M0; GT guard clean; frame list matches the TSV. Listed in `docs/blueprint_a_dev_log.md` |
| `outputs/20261208-201859_compare_seq_inputs_smoke_0009` | (failed) | — | first attempt of the 0009 check; stopped because Phase 0 L3 has no `anchors.csv` (led to `--no-anchors`); no result |

The E1-5 comparison ran with the comparison script before `--drives` / `--no-anchors` were
added; these options do not change the default path. The official check (Section 4) runs with
the committed version.

Cost [verified, eigen697 run]: about 190 ms per frame for TwinLiteNet++ + DA V2 + M0 +
image hashing and file writing (CUDA, RTX 4070); peak GPU memory allocated 1.18 GB.

## 3. Disk and time for the full runs [estimate]

- Frames: test 18,894 + dev 3,193 = 22,087 (frame-list TSV).
- Size: 1.877 MB per frame (E1-5 official run: 1,308,525,077 B / 697) → about **41.5 GB**
  (test ≈ 35.5 GB, dev ≈ 6.0 GB).
- Time: 22,087 × 0.19 s ≈ 70 min.
- Free on E: before the full runs: about 104 GB → about 62 GB after.

Only one copy of the full output is written: the preliminary check used the 697 Eigen frames
(1.3 GB), and the full runs are made once, on the clean commit, as the official record.

## 4. Official runs on the clean commit [plan]

```
python scripts/run_seq_inputs.py --split test --name clean_seq_inputs_test
python scripts/run_seq_inputs.py --split dev  --name clean_seq_inputs_dev
python scripts/compare_seq_inputs.py --run outputs/<clean_seq_inputs_test> \
    --reference outputs/20261208-120834_clean_e1_candidates_eigen_l3 --name clean_compare_seq_inputs_e1_5
```

Acceptance (fixed before the runs): the comparison passes on all 697 Eigen frames; every drive's
processed frame list equals the TSV; GT guard records no blocked access.

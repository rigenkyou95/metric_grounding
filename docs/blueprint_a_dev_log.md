# Blueprint A development log

Every run on development drives (D-A1; CLAUDE.md Section 6.1) is listed here, so the number of
configurations tried is visible. One line per run: date, work item, run directory, config
(and SHA256 where one exists), purpose, and whether any constant was chosen from it.

| Date | Item | Run | Config | Purpose | Constant chosen from it? |
|---|---|---|---|---|---|
| 2026-12-08 | T5 | `outputs/20261208-184341_dev_plane_estimates_0005` | `configs/experiments/e_a1_depth_plane.yaml` v1 | Debug the M2 / M2-band / M2-McC method stage on 0005 (GT guard clean, 153 / 147 / 153 of 154 frames valid) and check the pitch and roll sign conventions against the dev O2 run `outputs/20261208-173747_clean_oracle_plane_dev` (roll: Spearman ρ 0.83 between M2 and O2, same sign; M2 pitch median −0.37° below O2). | No. The config was written before this run and is unchanged. |
| 2026-12-08 | T6 | `outputs/20261208-201642_seq_inputs_smoke_dev` | `configs/protocols/kitti_seq_v1.yaml` (frozen) | Smoke test of `run_seq_inputs.py` on one dev drive (2011_09_28_drive_0001, 106 frames): frame list equals the TSV, GT guard clean, 106 valid M0 candidates. | No. The stage has no tunable constant. |
| 2026-12-08 | T6 | `outputs/20261208-212106_clean_seq_inputs_dev` | `configs/protocols/kitti_seq_v1.yaml` (frozen), clean commit b13abb2 | Official sequence inputs (masks, DA V2 raw output, M0) for all 3,193 frames of the 7 dev drives; 3,183 valid M0 candidates. | No. The stage has no tunable constant. |

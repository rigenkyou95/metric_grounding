# Blueprint A development log

Every run on development drives (D-A1; CLAUDE.md Section 6.1) is listed here, so the number of
configurations tried is visible. One line per run: date, work item, run directory, config
(and SHA256 where one exists), purpose, and whether any constant was chosen from it.

| Date | Item | Run | Config | Purpose | Constant chosen from it? |
|---|---|---|---|---|---|
| 2026-12-08 | T5 | `outputs/20261208-184341_dev_plane_estimates_0005` | `configs/experiments/e_a1_depth_plane.yaml` v1 | Debug the M2 / M2-band / M2-McC method stage on 0005 (GT guard clean, 153 / 147 / 153 of 154 frames valid) and check the pitch and roll sign conventions against the dev O2 run `outputs/20261208-173747_clean_oracle_plane_dev` (roll: Spearman ρ 0.83 between M2 and O2, same sign; M2 pitch median −0.37° below O2). | No. The config was written before this run and is unchanged. |
| 2026-12-08 | T6 | `outputs/20261208-201642_seq_inputs_smoke_dev` | `configs/protocols/kitti_seq_v1.yaml` (frozen) | Smoke test of `run_seq_inputs.py` on one dev drive (2011_09_28_drive_0001, 106 frames): frame list equals the TSV, GT guard clean, 106 valid M0 candidates. | No. The stage has no tunable constant. |
| 2026-12-08 | T6 | `outputs/20261208-212106_clean_seq_inputs_dev` | `configs/protocols/kitti_seq_v1.yaml` (frozen), clean commit b13abb2 | Official sequence inputs (masks, DA V2 raw output, M0) for all 3,193 frames of the 7 dev drives; 3,183 valid M0 candidates. | No. The stage has no tunable constant. |
| 2026-12-08 | T7 | (no run directory; probe script outside the repo) | SEA-RAFT wrapper, eval cfg `kitti-M.json` | Wrapper probe on 0005 frames 0–11: load, timing (batch 1: 90 ms per flow; batch 2: 190 ms), peak memory 1.1 GB, re-run bitwise identical; batch 1 vs batch 2 output differs by up to 0.20 px. | Yes, one implementation constant: `batch_size: 1` in `configs/methods/flow_sea_raft_v1.yaml` (so a pair's flow does not depend on what runs with it). No accuracy number was looked at. |
| 2026-12-08 | T7 | `outputs/20261208-220038_flow_smoke_dev` | `configs/methods/flow_sea_raft_v1.yaml` (frozen) | Smoke test of `run_flow.py` on 2011_09_28_drive_0001 (106 frames, 413 pairs, dense gap 1): GT guard clean, sizes 566 KB / 7.25 MB per sparse / dense pair, 209 ms per pair, peak GPU memory 0.58 GB. | No. |
| 2026-12-08 | T7 | `outputs/20261208-220246_flow_determinism_dev` + `outputs/20261208-220300_compare_flow_determinism_dev` | same | Determinism: re-run of the first 15 frames (49 pairs, 14 dense) in a new process, compared with the smoke run: 49 / 49 sparse and 14 / 14 dense files byte-identical. | No. |
| 2026-12-08 | T7 | `outputs/20261208-221505_clean_flow_dev` | `configs/methods/flow_sea_raft_v1.yaml` (frozen), clean commit 20f9fab | Official flow for all 7 dev drives (12,695 sparse pairs, gaps 1/2/3/5; 3,186 dense gap-1 pairs); GT guard clean. | No. The stage has no tunable constant. |

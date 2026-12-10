# T9 results: M5 self-calibration filter on the development drives

Status: **official record** (development drives only). Code committed as eab777a; every run was
re-run on clean commit 60891a0 (manifests: dirty = false; driver `outputs/t9_clean_60891a0.sh`
and its resume script). The clean runs are byte-identical to the preliminary runs of the dirty
tree except timing columns (`*_ms`) and input-run paths (`outputs/t9_clean_60891a0_compare.txt`).
No test drive was run with M5 or M3 (decision D-A16a). Labels: [verified] = checked in a run listed here;
[declared] = fixed in the config before the run; [inferred] = reading of the numbers, not tested.

Plan: `docs/blueprint_a_plan.md` Sections 4–6 and 8 (T9). Experiment config
`configs/experiments/t9_selfcal_dev.yaml` v1 (written before any T9 run; the M5 design, the
identification rule, the 144 + 12 candidate grid, the selection rule and the oracle sanity
checks are declared there). Decisions D-A15 (HA4c, option A) and D-A16 (stop at the
development result) in `docs/decisions.md`. Every run below is in `docs/blueprint_a_dev_log.md`.

## 1. What was added

- `src/metric_grounding/selfcal/`: `measurements.py` (road term P3, flow term P4, temporal
  coupling P8 with a tabulated δ(log γ)), `iekf.py` (joint iterated update, Huber IRLS on
  block Mahalanobis norms, χ² gate, Joseph form, stochastic clone), `runner.py` (causal drive
  runner, initialisation at the first valid road frame), `baselines.py` (M3: EMA, running median).
- Scripts: `run_selfcal_measurements.py` (method stage, GT guard in every worker),
  `run_selfcal.py` (grid / frozen modes), `run_selfcal_eval.py` (identification, selection,
  frozen scoring, oracle sanity), `make_scale_curves.py` (evaluation-side scale–metric curves).
- Tests: `tests/test_selfcal.py` (16: finite-difference Jacobians of every block, IEKF = linear
  KF, Huber, gate, causality bitwise, no output before the first road frame, GLS limit) and
  `tests/test_scale_curves.py` (3).

## 2. Runs (development drives, 7 drives, 3,193 frames)

| Stage | Official run (clean 60891a0) | Preliminary run (dirty tree) |
|---|---|---|
| measurements (GT guard clean) | `outputs/20261210-170217_clean_selfcal_meas_dev` | `20261210-100503_selfcal_meas_dev` |
| scale curves (evaluation side) | `outputs/20261210-163739_clean_scale_curves_dev` | `20261210-095854_scale_curves_dev` |
| noise identification | `outputs/20261210-171300_clean_selfcal_identify_dev` (equal to `configs/experiments/t9_noise_v1.yaml`, checked by the driver) | `20261210-102711_selfcal_identify_dev` |
| grid (144 M5 + 12 M3) | `outputs/20261210-171304_clean_selfcal_grid_dev` | `20261210-102725_selfcal_grid_dev` |
| selection | `outputs/20261210-171359_clean_selfcal_select_dev` | `20261210-102815_selfcal_select_dev` |
| oracle sanity | `outputs/20261210-171456_clean_selfcal_oracle_sanity_dev` (M5 constants: `outputs/t9_clean_60891a0_selected_candidate.yaml`, generated from the selection; also stored in the run's `config.yaml`) | `20261210-102938_selfcal_oracle_sanity_dev` |

`t9_noise_v1.yaml` keeps its provenance header naming the preliminary identification run, so
that its SHA256 matches the one recorded by the official grid run.

[verified] The measurement stage reproduces the frozen T8 gap-1 M4 pitch, roll and validity on
all 3,193 frames (identification run, `t8_equality.passed = true`). Measurement validity: road
3,192, gap-1 M4 2,923, gap-2 M4 2,388, P8 2,923 frames.

## 3. Results [verified]

All-pixel AbsRel (`standard_eigen`, read from the scale curves, as declared for the selection):

| Row | AbsRel |
|---|---|
| per-frame oracle scale (all-pixel median of gt / γ·D_rel) | 0.1131 |
| M2 single frame (= M3 EMA α = 1.0, the M3 selected by the rule) | 0.1276 |
| M5 selected (`m5_g1+2_p81_q1.0_r1.0_k10.0`) | 0.1331 |
| all 144 M5 candidates | 0.1331 – 0.1785 |
| best M3 with smoothing (EMA α = 0.5) | 0.1311 |

- No M5 candidate meets the declared 2σ coverage condition [0.85, 0.99] for both log γ and
  pitch (grid maxima 0.79 / 0.80, at r_mult = 3); the selection used the declared fallback.
  Selected candidate: 2σ coverage 0.70 (log γ) and 0.70 (pitch), 1σ 0.38 / 0.38.
- Geometry of the selected M5 vs M2: median |pitch − pitch_O2| 0.16° vs 0.28°, median
  |roll − roll_O2| 0.45° vs 0.66°. Jitter (median |Δ log γ|) 0.013 vs 0.020.
- Per date (M5 / M2): 09_26 0.113 / 0.109, 09_28 0.174 / 0.175, 09_29 0.133 / 0.133,
  09_30 0.135 / 0.121, 10_03 0.139 / 0.139.
- P8 on is better than P8 off at equal constants (e.g. 0.1331 vs 0.1348); gap 2 changes the
  result by < 0.0001; κ_f changes it by < 0.0001. The selected q_mult (1.0) is the upper edge
  of the declared grid.

Oracle sanity (declared in the config):
- Exact limit v1 (multiplier 1e6): max relative error 1.02e-6 on 1 of 3,176 frames, tolerance
  1e-6 → **fails as declared**. The residual scales as 1 / multiplier, so the check was revised
  (config `t9_selfcal_dev.yaml` version 2, `exact_q_multiplier` 1e8; commit 6890ab9; check design
  only). **Exact limit v2: max relative error 1.02e-8 on 3,176 frames → passes** [verified;
  `outputs/20261211-003709_clean_selfcal_oracle_sanity_v2_dev`, clean commit 28dd955]. Both
  versions are reported.
- Approximate: with O2 pitch / roll / H, the per-frame limit gives 0.1279 (equal to M2) and the
  selected temporal constants give 0.1348 (+5.4 %, limit 2 %) → **fails**.

## 4. Reading [inferred]

- With DA V2 relative depth, better camera geometry does not improve depth accuracy: the
  per-frame O2 limit equals M2. The remaining gap to the per-frame oracle scale (0.1276 vs
  0.1131) is a mismatch between the road-pixel scale and the whole-image scale.
- Temporal smoothing makes depth worse even with perfect geometry. A likely reason is that the
  road-term errors are strongly correlated between neighbouring frames (they cannot be averaged
  out) while DA V2's scale really changes from frame to frame (smoothing adds lag). The low
  coverage points the same way: the filter treats correlated errors as independent.
- Consequence for the hypotheses: HA4c (M5 better than M2) is expected to fail and HA6
  (calibrated coverage) failed on development data. Following D-A16, M5 v1 is not frozen now;
  it becomes an ablation row if a later method is pre-registered.

## 5. Open items

- None for T9. The exact check v2 is done (Section 3); the approximate check still fails
  (exact-limit AbsRel 0.1279 with multiplier 1e8, filtered 0.1348, +5.4 %).
- The metric-FM road-scale check (D-A16b) is reported in `docs/fm_road_scale_check_results.md`.

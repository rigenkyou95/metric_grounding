# R1 development log (DDAD development scenes, exploratory, D-A23.4)

Every R1 run and every choice made during R1, so that the number of configurations tried is
visible. Plan: `docs/r1/r1_ddad_plan.md`; config: `configs/experiments/r1_ddad_explore.yaml`.
Preliminary = run on a dirty tree.

## Code (2026-12-15, before the plan was confirmed; no DDAD data touched)

| File | Content | Tests |
|---|---|---|
| `src/metric_grounding/eval/failure_decomp.py` | oracle ladder (scale, depth affine, inverse-depth affine, band scale), failure types, DIMED pooled numbers | `tests/test_r1_failure_decomp.py` (11, incl. O1) |
| `src/metric_grounding/verify/pairwise.py` | ordered-pair grid statistics (signed, abs, struct), committee scores, S6' | `tests/test_r1_pairwise.py` (6), incl. bitwise equality with the V0 / E3 pair disagreement |
| `src/metric_grounding/eval/scene_monitor.py` | between-scene share, within-scene AUROC, first-N split, causal running median, fast CRC threshold, cross-fitted CRC | `tests/test_r1_scene_monitor.py` (9), incl. fast CRC = `eval.crc.crc_threshold` on 200 random cases and a causality test |
| `src/metric_grounding/eval/r1_analysis.py` | labels and types, committee definitions, AUROC entries, scene concentration, first-N table, kill checks T1 / T1' / T2 | `tests/test_r1_analysis.py` (8) |
| `scripts/run_r1_ddad_decomp.py` | step A (evaluation side), T0 gate against the E3 eval run | worker smoke test on synthetic npz only |
| `scripts/run_r1_ddad_pairs.py` | step B (method side, GT guard), T0 gate against the E3 s3 column | worker smoke test on synthetic npz only |
| `scripts/run_r1_ddad_analysis.py` | step C tables, kill checks; diagnostics 6a-6c added after the first results (choices 5-7) | helpers unit-tested; diagnostics not unit-tested (they reuse tested helpers) |

Choices made while writing the code (none looked at any DDAD result):
1. Rows per condition: D-cal rows are the camera-input variants plus DA-V2 (with calibration you would
   feed K); the RGB-only variants serve D-cal only as committee members and for S7. D-uncal rows are the
   four variants without camera input. A third, descriptive "e3_style" condition keeps the E3 reading
   (uncalibrated models monitored with calibration-based signals) for contrast.
2. The LOSO combination of a condition uses every signal of the condition that is finite on all frames of
   the row, B2 included; no signal selection inside a condition.
3. Sequential rule added next to the two first-N rules: causal running median of the signal within the
   scene ("cumulative"), the plain form of the "accumulate within the scene" idea of
   `replanning_after_e3.md` 3.4.
4. Bootstrap CIs only for labels q80 and AbsRel > 0.15 and only on stable rows (cost); per-type AUROC
   CIs only for the combination.

## Plan confirmed (2026-12-15)

User reply "123按推荐进行4选择O1": items 1-3 as recommended, option O1 only. O1 added to
step A (`eval/failure_decomp.sigma_error_spearman`, test added) and to the analysis (`sigma_check.csv`).
Before the first run: no GPU compute process and no other Python process running (nvidia-smi, tasklist).

## Runs

| Run | Step | Notes |
|---|---|---|
| `20261215-012503_r1_ddad_decomp_dev` | A (eval side) | 88,900 rows (7 variants x 6,350 frames x r80/r200), 6 min, 6 workers; T0 pass: every recomputed E3 column identical to `20261213-154735` (max abs diff 0); dirty tree (other threads' uncommitted files + R1 code), preliminary |
| `20261215-013123_r1_ddad_pairs_dev` | B (method side) | 6,350 frames, 42 ordered pairs x (signed, abs, struct, n), S6' for 3 variants; 7 min; guard: 0 blocked opens, eval package not imported; T0 pass: frozen S3 rebuilt from pairs equals the E3 s3 column exactly on 44,450 rows; preliminary |
| `20261215-013814_r1_ddad_analysis_dev` | C | **failed** in the O1 table (variants without sigma have an all-empty column; bug in my check, not a data issue). Tables 1-5 were written but are not used; fixed the check and re-ran |
| `20261215-014338_r1_ddad_analysis_dev` | C | completed, 5 min; tables 1-6 and kill.json; T1 / T1' / T2 not triggered. Superseded by `020630` (same tables, bitwise identical, plus the diagnostics below) |
| `20261215-015150_r1_ddad_analysis_dev` | C + 6a | adds `combo_diag.csv` (choice 5); tables 1-6 and kill.json bitwise identical to `014338` |
| `20261215-015921_r1_ddad_analysis_dev` | C + 6a + 6b | adds `pair_law.csv` and `summary.json:pair_law` (choice 6); earlier tables bitwise identical |
| `20261215-020630_r1_ddad_analysis_dev` | C + 6a-6c | adds `shared.csv` (choice 7); earlier tables bitwise identical |
| `20261215-021642_r1_ddad_analysis_dev` | C + 6a-6c | after the role refactor (choice 8): every table bitwise identical to `020630` except `boundary.csv`, which gains the column `mean_abs_rel` (other columns identical) |
| `20261215-022711_r1_ddad_analysis_dev` | C + 6a-6c | **reference step C run for the report and the v2 list**; adds `summary.json:pair_law.*:spearman_ratio_auroc` (q80: -0.776 over 42 pairs, -0.780 over 36 cross-architecture pairs); every CSV bitwise identical to `021642`; dirty tree, preliminary |

## Choices made after the first step C results (2026-12-15; each one is a look at the data)

5. **Combo diagnostics (6a).** The D-uncal LOSO combo of UniDepthV2 RGB met the T1'(b) bar although the
   uncalibrated committee signals s3u (0.297) and s6p (0.245) were below 0.5. Added: full-data logistic
   coefficients, a LOSO combo without the committee signals (s3, s3u, s6p, s7), and the median scale bias of
   the row and of each committee member in failure and non-failure frames. Descriptive only; the T1' rule and
   its outcome are unchanged.
6. **Single-reference law (6b).** To test the Q4 mechanism directly: AUROC of the disagreement with one
   reference model for all 42 ordered pairs, against the accuracy ratio dev_mean(reference) /
   dev_mean(target). Bins (< 0.5, 0.5-1, >= 1) and the cut-offs 0.80 / 0.55 were chosen after seeing the
   committee table, so the bin counts are descriptive, not a test.
7. **Shared difficulty (6c).** To look at why UniDepthV2 + K is not monitorable (D-A23.1 direction 3):
   Spearman of frame AbsRel (raw and after oracle scale) between every pair of variants and the q80
   co-failure rate. GT-based, descriptive.
8. **Test role for step E (code only; no test data read).** New `utils/r1_inputs.py` (role inputs, step E
   gate; `tests/test_r1_inputs.py`, 2 tests). The three scripts accept `--role test`, which calls
   `utils/prereg.check_preregistration` with `docs/r1/r1_v2_hypotheses.md` and refuses unless that file is
   committed, declares the config SHA256 and the tracked tree is clean (checked: all three refuse now,
   no run directory created). Config: `inputs_test` (the official E3 test runs at ed1b8ef; their configs
   list exactly these inference runs), `step_e`, and `dev_mean_abs_rel` (the development means of
   `020630`; committee membership "better" and the pair-law ratio now read these fixed values for every
   role, and a development run checks that it reproduces them to 1e-12).

## Decisions after the results (2026-12-15)

User reply "T1选A并提交": T1' is recorded as not triggered (rule as written); whether D-uncal monitoring
transfers is hypothesis H3 of `docs/r1/r1_v2_hypotheses.md`, tested in R2. Whether a failed H3b counts as
R2-kill is left to the R2 pre-registration (report Section 8 notes the inconsistency between option A's
wording and the v2 list). Commit of the R1 files only; `CLAUDE.md`, `docs/decisions.md` and
`docs/replanning_after_e3.md` belong to other threads and stay uncommitted. The decision is to be copied
into `docs/decisions.md` once that file's pending changes are committed.

Before the commit, line endings of the R1 text files were normalised to LF (the repository's `.gitattributes`
has `eol=lf`; my edits had written CRLF). Content is unchanged; the config SHA256 changes from `d413fba7cec5…`
(CRLF; recorded in the manifests of the preliminary runs above) to `73e077da87e7…` (LF; declared in the v2 list).

## Clean re-run and step E (2026-12-15, commit 473a195, clean tree)

Driver `outputs/r1_clean_runs.sh` (serial; log `outputs/r1_clean_runs.console.log`); no GPU process, no other
Python process before the start. Gate for the test role passed (v2 list committed, config SHA256 73e077da…).

| Run | Role | Notes |
|---|---|---|
| `20261215-024406_r1_ddad_decomp_dev` | development | **official**; T0 pass; `decomp_per_frame.csv` bitwise identical to the preliminary `012503` |
| `20261215-025016_r1_ddad_pairs_dev` | development | **official**; T0 pass; `pairs_per_frame.csv` bitwise identical to `013123` |
| `20261215-025647_r1_ddad_analysis_dev` | development | **official**; every CSV and kill.json bitwise identical to the preliminary `022711` |
| `20261215-030251_r1_ddad_decomp_test` | test (step E) | 50 scenes, 3,950 frames; T0 pass against the E3 test eval run |
| `20261215-030649_r1_ddad_pairs_test` | test (step E) | T0 pass against the E3 test s3 column |
| `20261215-031052_r1_ddad_analysis_test` | test (step E) | descriptive; see `docs/r1/r1_ddad_results.md` Section 10 |

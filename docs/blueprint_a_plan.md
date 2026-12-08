# Blueprint A: experiment design, code design and work breakdown (v2)

Status: **v2, accepted by the user on 2026-12-08 (decisions D-A1–D-A8 in `docs/decisions.md`; D-A9 adds the M2-McC row to E-A1).** Nothing in this document has
been run. v2 replaces the v1 work list of the same day. It adds the observation model, the
observability predictions, the experiment matrix with pre-declared hypotheses, the code
architecture, storage and traceability rules, and a revised thread breakdown.

Labels: **[verified]** = checked in this repo or on disk; **[derived]** = algebra in this
document, not yet checked numerically; **[plan]** = proposal; **[hypothesis]** = to be tested.

---

## 1. Goal and what E1 established

**Blueprint A:** a training-free, online, probabilistic self-calibration. For every frame it
estimates the depth model's scale and shift together with the camera-to-road geometry (pitch,
roll), from (i) a spatial road-geometry term and (ii) a temporal optical-flow term (SEA-RAFT),
fused by a recursive estimator. It replaces the fixed pitch and the legacy HOLD state machine.

E1 facts this design builds on [verified, `docs/e1_4_results.md`, `docs/e1_5_6_results.md`,
official record at f9ea919]:
- F1. Extrinsics dominate the geometry-candidate error. On road held-out pixels, `s_geo` with
  fixed (H = 1.65 m, pitch 0°) has AbsRel 0.0752. With per-date LiDAR-fitted (H, pitch) it is
  0.0540 (−28 %), with leave-one-drive-out 0.0543, and with per-drive 0.0521.
- F2. Per-date pitch ranges from −0.04° to +1.77° and H from 1.63 to 1.79 m. The sign of the
  anchor error flips with the date.
- F3. The DA V2 road disparity has a shift (the LiDAR-fitted affine model is 32 % better), but an
  affine fit on the road anchors is 11 % worse than scale-only: the anchors cannot identify the
  shift. 60 % of the anchors lie at 8–12 m.
- F4. A residual positive bias remains at 25–40 m (+5 % to +9 %) even with oracle extrinsics.
  Its cause is open (road slope / non-planarity / far-end segmentation).

Local data [verified 2026-12-08]:
- 29 KITTI raw drives (the 28 Eigen-test drives and 0005), 19,048 frames. Every frame has
  image_02, Velodyne and OXTS, except 0009: 447 images, 443 Velodyne scans.
- Dates: 09_26 has 22 drives, 09_28 has 1, 09_29 has 1, 09_30 has 3 and 10_03 has 2.
- The E1-5 candidate run (`outputs/20261208-120834_clean_e1_candidates_eigen_l3`) already
  stores DA V2 relative depth, masks and anchors for the 697 Eigen frames.
- Free disk space is 129 GB on E: and 175 GB on D: (Section 4.4).

---

## 2. Observation model and observability [derived]

### 2.1 Notation
- Normalized ray of pixel (u, v): `r = K⁻¹ [u, v, 1]ᵀ = (x̄, ȳ, 1)`; a point on it is `X = Z r`.
- Road plane in camera frame t: `nᵀ X = H`, with n the unit normal pointing to the road
  (camera +Y is down). Define the **plane inverse-depth vector** `g = n / H`, so for every
  road pixel
  `1 / Z = gᵀ r = g_x x̄ + g_y ȳ + g_z`.
  With zero roll, `n = (0, cos φ, sin φ)`, which gives exactly the E1 formula
  `1/Z = sin φ / H + cos φ · ȳ / H` (`eval/oracle_extrinsics.py`). Roll ψ adds `g_x`.
- DA V2 relative output (E1 convention, `geometry/robust_fit.py`): `raw = a / Z + b`. Scale-only
  means b = 0, so `Z = a / raw` and a equals the legacy scale `s`.

### 2.2 Spatial road term (one frame)
On road pixels: `raw(p) = a gᵀ r(p) + b + ε = c_x x̄ + c_y ȳ + c_0 + ε`, with
`c_x = a g_x`, `c_y = a g_y` and `c_0 = a g_z + b`. This is a plane in (x̄, ȳ) that a robust
fit gives directly from dense road pixels. No `Z_geo` and no assumed pitch are needed.

Unknowns: a, b, φ, ψ, H (5). The fit observes 3 numbers:
- **P1 (pitch–shift confound).** g_z (that is, sin φ / H) and b only enter through c_0. One frame
  of road cannot separate pitch from shift.
- **P2 (scale–height confound).** a and H only enter as `a / H`. No image term identifies H.
- **P3.** With b = 0 and H known, the road term alone gives a, φ and ψ in closed form:
  `n = c / |c|`, `a = H |c|`, `c = (c_x, c_y, c_0)`. This is the "depth-plane" estimator
  (M2, Section 3). If the true b ≠ 0, its pitch is biased by
  `Δ(sin φ) = H · b / a`, which is about `H · b / a` rad. E1's anchor-fitted median
  `b / a = −0.0015 1/m` would give about −0.14°. This prediction is tested in E-A1.

### 2.3 Temporal flow term (two frames)
- For a static road point, `X_t = R X_{t−1} + T`. With the plane of frame t−1 this gives
  `X_t = (R + T g_{t−1}ᵀ) X_{t−1}`. The road homography in normalized coordinates is
  `G = R + T gᵀ` (8 degrees of freedom once scale is fixed).
- **P4.** From road flow alone, G gives R, n and `T / H` (direction and magnitude in units of
  H), up to the usual two-fold ambiguity, which the constraints "road below the camera" and
  "positive depth" resolve. This needs no depth network.
- **P5.** Combined with P1: the flow fixes n (so g_z / |g| is known), and the road term then
  gives `b = c_0 − a g_z`. The full set (a, b, φ, ψ) becomes identifiable given H. H stays
  unobservable (P2): an error in H remains a global scale error in a, in T and in depth.
- **P6 (degenerate cases).** If |T| → 0 (car stopped), n is unobservable from flow. Pure
  rotation gives the same. A short baseline gives weak information. Pixels near the focus of
  expansion carry no parallax.
- **P7 (precision of b).** Even with n known, b comes from the intercept c_0 of the road fit.
  Road pixels cover only a narrow ȳ range, so c_0 is an extrapolation (the cause of F3).
  Static non-road pixels triangulated from flow with the metric `T = (T/H)·H` give
  `raw = a / Z_tri + b` over a wider 1/Z range. They can sharpen b but have errors that grow
  with Z² and near the focus of expansion. Moving objects must be rejected
  (epipolar / forward-backward residual).
- **P8 (temporal coupling).** For static correspondences, raw_t and raw_{t−1} together with
  (R, T) link (a_t, b_t) to (a_{t−1}, b_{t−1}). This is the "relative scale" information that
  flow alone provides. Without the road term (P3/P5) it drifts.
- **P9 (H with a speed sensor, optional).** If vehicle speed is available (wheel odometry;
  simulated with OXTS speed), `H = |T| / |T/H|` becomes observable. This is a separately named
  sensor-assisted variant (`odo_*`). It is never mixed with the RGB-only method.

These statements are checked symbolically and numerically on synthetic scenes in T2 before
any real-data run. The Fisher information of each observation set gives the expected standard
deviation of b and φ under realistic noise, so we know beforehand whether b can be estimated at
all.

---

## 3. Methods compared [plan]

All methods use the same DA V2 relative depth (vits, as in Phase 0/E1), the same TwinLiteNet++
road masks and H = 1.65 m unless stated. **No method opens LiDAR or OXTS** (GT guard), except
oracles and the explicitly named `odo_*` variant.

| ID | Method | Temporal | Shift b | Pitch / roll |
|---|---|---|---|---|
| M0 | Legacy candidate `s_geo` (fixed H, pitch 0) | no | no | fixed |
| M1 | Legacy HOLD state machine on M0 (port, A3) | yes | no | fixed |
| M2 | Depth-plane, one frame (P3) | no | no (assumed 0) | estimated |
| M2-McC | McCraith et al. (arXiv 2009.07714) style, one frame: road pixels back-projected with `D_rel = 1/raw`, LMedS plane fit in **depth** space, scale `s = H / c` (c = plane distance), scale-only (D-A9) | no | no | estimated |
| M3 | M2 + causal smoothing (EMA / running median; strong naive baseline) | yes | no | estimated |
| M4 | Flow-plane + depth, one frame pair (P4/P5) | pair | optional | from flow |
| M5 | **Blueprint A filter**: road term + flow-plane + temporal coupling | yes | yes | estimated |
| M5-x | Ablations: −flow, −road, −shift, −temporal coupling, −static points | | | |
| M6 | `odo_*`: M5 + vehicle speed (H estimated) | yes | yes | estimated |
| O1 | `oracle_date_extrinsics` / `oracle_drive_extrinsics` (E1-6b) | — | — | LiDAR |
| O2 | `oracle_frame_plane`: per-frame LiDAR road plane (pitch, roll, H) in M0 / M2 | — | — | LiDAR |
| O3 | `oracle_frame_scale`, `oracle_frame_affine` (E1) | — | — | — |
| R | Metric FMs raw (UniDepthV2 etc., E1-4), as reference rows only | — | — | — |

**M5 specification (to be frozen in the pre-registration, T9):**
- State `x_t = (log γ_t, φ_t, ψ_t)` (D-A10: the shift δ is dropped after E-A0 triggered the
  kill criterion; Greek state symbols, γ = scale a, δ = shift b). H is a fixed prior (1.65 m in
  the RGB-only method).
- Process model: random walks. Ablation: φ as slow component + AR(1) suspension component.
- Measurements:
  - road-plane coefficients `c_t` with covariance from the robust fit;
  - flow-plane `(n_t, T_t/H)` with covariance;
  - static-point temporal coupling (P8);
  - optional triangulated static points (P7).
- Estimator: iterated EKF. Each update iterates with Huber-weighted measurements. A χ² gate
  replaces the HOLD logic: a rejected or missing measurement makes the filter predict only,
  with growing covariance.
- Causal: frame t uses frames ≤ t only.
- Alternative (decision D-A6): fixed-lag sliding-window MAP over past frames only.

---

## 4. Data, splits, protocol, storage [plan]

### 4.1 Splits (decision D-A1)
- **Test:** the 28 Eigen-test drives (all frames, 18,894 frames). 0005 (154 frames, date 09_26,
  not in Eigen test) joins the development set.
- **Development:** Eigen-**train** KITTI raw drives, at least one per date and two for 09_26.
  Sizes are checked by HTTP HEAD first, and the download starts only after the user's yes.
  Every tuned constant (noise levels, gates, frame gap, smoothing constant of M3) is chosen on
  development drives only. Test drives are run once per frozen configuration.

### 4.2 Protocol `kitti_seq_v1` (new frozen file, `configs/protocols/kitti_seq_v1.yaml`)
- **Frame sets:**
  - every frame of every test drive (temporal metrics need all frames);
  - the 697-frame Eigen subset, taken from the same causal runs and comparable with E1;
  - subsets `all` / `excl_dev` as in E1.
- **Evaluation geometry:**
  - GT: monodepth2 projection (primary) and legacy_v1 camera-Z (anchor/plane analyses);
  - Garg crop; 1 < gt < 80; clip to [1, 80];
  - pixel sets road_heldout and all `standard_eigen` pixels, with paired intersections as in E1.
- **Frames without Velodyne** (4 in 0009): not evaluated, but methods still run through them.
- **Statistics:**
  - **cluster bootstrap over drives** (frames within a drive are correlated), 10,000
    resamples, fixed seed;
  - paired differences between methods on identical pixels;
  - per-date breakdown always reported (only 5 dates: date-level claims are descriptive).

### 4.3 Metrics
- **Depth:** AbsRel, RMSE, δ1 (mean over frames), road held-out and all pixels.
- **Geometry:** pitch and roll error against O2 (median |error|, per-date bias); H error
  for M6 only.
- **Temporal**, on `ρ_t = oracle_frame_scale_t / γ_t`:
  - median |log ρ|;
  - jitter = median |Δ log γ_t| between consecutive frames;
  - drift = slope of log ρ against travelled distance per drive (distance from OXTS, evaluation
    side only);
  - longest stretch without a valid update, and coverage (fraction of frames with output).
- **Uncertainty (needed for a "probabilistic" claim):**
  - coverage of the 1σ / 2σ intervals of log γ and φ against the oracles;
  - mean NEES.
- **Cost:** ms per frame and peak GPU memory on the RTX 4070.

### 4.4 Storage budget (decision D-A7)
The full test set is about 19k frames:
- DA V2 raw float32 (as in E1): about 1.86 MB/frame, about 36 GB.
- Masks: < 1 GB.
- Flow: stored as sparse correspondences, not dense fields. A stride-4 grid with
  forward-backward error is about 0.3 MB/frame, about 6 GB. Dense float16 forward+backward would
  be about 70 GB.
- GT: sparse LiDAR projections, about 0.2 MB/frame per projection, about 8 GB.
- Development drives: about 15 GB raw data (to be measured).

That is about 65 GB on E: (129 GB free). Every GPU stage checks free space before it starts.

---

## 5. Experiments and pre-declared hypotheses [plan; thresholds editable by the user until the first result]

| Exp | Question | Data | Methods | Hypothesis and rule |
|---|---|---|---|---|
| E-A0 | Do the derivations hold? | synthetic | T2 code | Recover known (a, b, φ, ψ, R, T/H) to numerical precision without noise. The Jacobian rank matches P1–P6. Fisher-based std of b and φ for realistic noise is reported **before** E-A3. |
| E-A1 | How much does single-frame depth-plane pitch give, and is its error the P1 confound? | Eigen 697 (stored E1-5 inputs; no tuned constant) | M0, M2, M2-McC, O1, O2, O3 | M2-McC is a descriptive reference row (no hypothesis); its LMedS constants (sample count, seed) are fixed before the run, not tuned (D-A9). **HA1a:** M2 closes ≥ 50 % of the gap M0 → O1-date on road held-out AbsRel. **HA1b (confound):** per frame, `φ_M2 − φ_O2` regressed on `H·(b/a)_oracle_affine` gives slope 95 % CI containing 1 and Spearman ρ ≥ 0.3. Failure of HA1b means the error is not mainly the shift. |
| E-A2 | Does road flow give pitch independently of depth? | dev, then test (frozen) | M4 flow-plane only, O2 | **HA2:** for speed > 2 m/s, median `|φ_flow − φ_O2|` ≤ 0.3° and per-date bias ≤ 0.2°. Report against speed, yaw rate and frame gap. Validation: `|T/H|·1.65` against OXTS distance (evaluation side). |
| E-A3 | With flow pitch, does the shift term help now (revisit H2)? | dev, then test | M4 scale vs affine, ± static points | Same rule as E1 D6: affine needed if all-pixel held-out AbsRel improves ≥ 10 % relative and wins ≥ 60 % of frames; not needed if < 3 %. |
| E-A4 | Main: does the filter work? | test (frozen M5) | M0, M1, M2, M3, M4, M5, O1, O2 | **HA4a:** road held-out AbsRel of M5 ≤ 0.0646 (≥ 50 % of the M0 → O1-date gap, Eigen 697 subset, comparable with F1). **HA4b:** M5 beats M1 and M3 on all-pixel AbsRel (paired, cluster bootstrap 95 % CI of the difference excludes 0). |
| E-A5 | Drift and stability | test | M5, M5 −road, M1, M3 | **HA5:** drift slope of M5 not significantly ≠ 0. M5 −road drifts (shows the road term is necessary). M5 jitter ≤ M1 jitter. |
| E-A6 | Is the uncertainty calibrated? | test | M5 | **HA6:** 2σ coverage of log γ and φ in [0.85, 0.99]. |
| E-A7 | Ablations and sensitivity | test | M5-x, H prior ±5 %, M6 | Descriptive. Shows what each term contributes, and that an H error maps 1:1 to scale (P2), which M6 removes. |
| E-A8 | (optional) Metric FMs | test | UniDepthV2 / MoGe-2 / Depth Pro with M5-style calibration | Descriptive, against E1-4 headroom. |

Kill / re-plan criteria (decided now so that they cannot drift):
- If E-A0 shows that the Fisher-based std of b with flow is larger than |b| typical of
  `oracle_affine` (from E1), the shift term is dropped from M5 before any test run.
  M5 then becomes (a, φ, ψ). **Applied 2026-12-08 (D-A10):** E-A0 triggered the criterion;
  M5 v1 state is (log γ, φ, ψ).
- If HA2 fails clearly (median pitch error > 0.6°), the flow term is kept only for temporal
  coupling (P8). The paper claim moves to the depth-plane + filter.

---

## 6. Code design [plan]

### 6.1 New and changed modules (`src/metric_grounding/`)
- `geometry/plane.py`:
  - conversions (φ, ψ, H) ↔ n ↔ g;
  - `inverse_depth_on_plane(g, rays)`;
  - horizon line.
  - Tests: equals `anchors.camera_z_depth` at ψ = 0 to 1e-12; round trips.
- `geometry/depth_plane_fit.py`:
  - robust fit of `raw = c·r` on road pixels, with the existing Huber procedure extended to 3
    regressors, and a covariance;
  - `decompose_b0(c, H)` (P3) and `solve_ab_given_n(c, n, H)` (P5).
  - Tests: synthetic recovery and the P1 bias formula.
- `geometry/homography.py`:
  - plane-induced homography `G = R + T gᵀ`;
  - robust estimation from normalized correspondences;
  - decomposition with disambiguation;
  - Gauss–Newton refinement on (R, T/H, n).
  - Tests: synthetic recovery, degeneracy flags (|T| small, pure rotation).
- `geometry/triangulation.py`: two-view triangulation with known (R, T); parallax angle;
  tests.
- `flow/sea_raft.py` (wrapper, vendored code in `third_party/SEA-RAFT` pinned to a commit),
  `flow/correspondences.py` (forward-backward check, stride-k sampling, road / non-road split).
  Tests: wrapper shape and determinism, consistency check on synthetic flows.
- `selfcal/`:
  - `state.py`;
  - `measurements.py`: each measurement with h(x), an analytic Jacobian checked against finite
    differences in tests, and R;
  - `iekf.py`: predict, iterated update, Huber reweighting, χ² gate;
  - `baselines.py` (M3);
  - `runner.py`: the causal loop over a drive.
- `legacy_v1/hold_state_machine.py`: port of the legacy video state machine (A3), bit-compat
  tests against the legacy record.
- `analysis/observability.py`: Jacobian rank and Fisher information for synthetic
  configurations (E-A0).
- `data/sequences.py` (drive frame lists, timestamps, pair selection),
  `data/oxts.py` (reader; guarded: evaluation and `odo_*` only).
- `eval/`:
  - `oracle_plane.py` (O2: robust LiDAR road-plane fit per frame; validated against E1-6b
    per-date fits);
  - `temporal_metrics.py`, `uncertainty_metrics.py`, `bootstrap.py` (cluster bootstrap);
  - `protocols.py` gains `kitti_seq_v1`.

### 6.2 Entry points (`scripts/`); estimation and evaluation stay separate
| Script | Stage | Reads GT? |
|---|---|---|
| `run_seq_inputs.py` (DA V2 + masks for whole drives; reuses the L3 candidate code) | method | no (guard) |
| `run_flow.py` (SEA-RAFT, sparse correspondences) | method | no (guard) |
| `run_plane_estimates.py` (M2, M4 per frame) | method | no (guard) |
| `run_selfcal.py` (M3, M5, M5-x; `--odo` for M6 only) | method | no (guard; OXTS allowed only with `--odo`) |
| `run_hold_baseline.py` (M1) | method | no (guard) |
| `run_oracle_plane.py` (O2) | oracle | yes |
| `run_seq_eval.py` (all metrics, bootstrap) | evaluation | yes |
| `run_observability.py` (E-A0) | synthetic | no |
| `compare_legacy_video.py` (A3 check) | check | no |

### 6.3 Tests that guard the claims
- **Causality test:** changing frames > t leaves the M5 output at t bitwise unchanged.
- **GT-guard test:** every method entry point fails if it tries to open Velodyne, OXTS or GT
  files.
- **Equivalence tests:**
  - `run_seq_inputs` reproduces the E1-5 candidates bitwise on the 697 frames;
  - M2 with the plane forced to (φ = 0, ψ = 0) and b = 0 equals the legacy scale structure on
    synthetic data.
- **Determinism:** SEA-RAFT re-run on a fixed subset is bitwise identical (or the max
  difference is recorded if cuDNN does not allow it).
- **Oracle sanity:** feeding O2 plane measurements into M5 must reach approximately O2
  performance (pipeline upper bound, labelled oracle).

---

## 7. Traceability rules [plan; extends CLAUDE.md Section 8]

- Every run: `outputs/<YYYYMMDD-HHMMSS>_<name>/` with manifest, config snapshot, per-frame
  CSV and log, as in Phase 0 / E1.
- **Provenance chain (new):** a run that consumes another run records in its manifest the input
  run directory, that run's `manifest.json` SHA256, and a SHA256 list of the consumed files
  (`input_sha256.json`, as E1-5 already does). `run_seq_eval.py` refuses inputs whose hashes do
  not match.
- **Frozen configs:** `configs/methods/selfcal_v1.yaml` is frozen at the end of development
  tuning. Its SHA256 goes into the pre-registration document, which is committed (after your
  approval) **before** any test-drive run of M5. Any later change creates `selfcal_v2.yaml`,
  and both are reported.
- **Development log:** every development run is listed in `docs/blueprint_a_dev_log.md`, so the
  number of configurations tried is visible.
- **Official results:** re-run on a clean commit; the dirty-tree runs are kept as preliminary.
  Nothing is committed without your explicit "提交".

---

## 8. Work breakdown (one thread each)

| T | Title | Depends on | Wave | Done when |
|---|---|---|---|---|
| T0 | CLAUDE.md stage update (proposed diff) | — | 1 | Diff approved and applied (new stage "A", anti-leakage rules for dev/test drives, OXTS as evaluation-only). |
| T1 | Related-work and novelty memo | — | 1 | `docs/blueprint_a_related_work.md`: closest work (ground-plane VO scale: Song & Chandraker 2014, arXiv 2101.05995, Wagstaff & Kelly; GVDepth ICCV 2025; Gamma-from-Mono arXiv 2512.04303; FUMET ECCV 2024, to verify; online pitch estimation; FM test-time scale), each with what it estimates, whether it is training-free / online / FM-based. Ends with 1–3 claimed contributions, each tied to an E-A experiment. |
| T2 | Theory, observability, geometry core | — | 1 | `docs/blueprint_a_observability.md`; `geometry/plane.py`, `depth_plane_fit.py`, `homography.py`, `triangulation.py`, `analysis/observability.py` with tests; E-A0 run and report. |
| T3 | Sequence protocol, data layer, splits, oracle plane | D-A1 | 1 | `kitti_seq_v1.yaml`, `data/sequences.py`, `data/oxts.py`, frame lists with hashes; dev drives downloaded after size check and your yes; GT projections cached; O2 run, checked against E1-6b per-date fits. |
| T4 | HOLD state machine port and reproduction | — | 1 | `legacy_v1/hold_state_machine.py`; per-frame scale and states equal to the legacy seven-video record (tolerance fixed before the run); tests. |
| T5 | E-A1 depth-plane on Eigen 697 | T2 (plane modules), T3 (O2) | 2 | Results section HA1a / HA1b; no tuned constant. |
| T6 | Sequence inputs for all frames | T3 | 2 | `run_seq_inputs.py` run on test + dev drives; bitwise equal to E1-5 on the 697 frames. |
| T7 | SEA-RAFT integration | T3, D-A2 | 2 | Vendored code + weights hash in `docs/weights.md`, training-data note, wrapper tests, `run_flow.py` run with determinism check, runtime and memory. |
| T8 | Flow-plane and E-A2 / E-A3 | T2, T6, T7 | 3 | Dev tuning logged, config frozen, test results for HA2 and the E-A3 rule. |
| T9 | Filter: pre-registration, implementation, dev tuning | T2, T5, T8 | 4 | Pre-registration doc + frozen `selfcal_v1.yaml` committed before any test run; `selfcal/` with causality and Jacobian tests; oracle sanity passed. |
| T10 | Main evaluation E-A4 to E-A7 | T4, T9 | 5 | Results doc, clean-commit official record. |
| T11 | (optional) E-A8 metric FMs | T10 | 6 | Results section. |

Parallel start: T0, T1, T2, T3 and T4 do not depend on each other. T5 can follow as soon as
`plane.py` / `depth_plane_fit.py` (T2) and O2 (T3) exist.

---

## 9. Decisions for the user (recommendation first)

- **D-A1 development drives:** download Eigen-train drives per date, test = 28 Eigen-test
  drives. Alternative: leave-one-date-out on test drives (no download, but tuning touches
  test data).
- **D-A2 SEA-RAFT weights:** a checkpoint not fine-tuned on KITTI (Tartan-C-T family); the
  KITTI-fine-tuned one reported once as a secondary row.
- **D-A3 HOLD baseline:** T4 is mandatory before T10 (CLAUDE.md).
- **D-A4 thresholds:** those in Section 5 (HA1–HA6 and the kill criteria).
- **D-A5 statistics:** cluster bootstrap over drives as the primary uncertainty estimate.
- **D-A6 estimator:** iterated EKF as primary, fixed-lag sliding-window MAP only as an ablation.
- **D-A7 storage:** DA V2 raw in float32 (bitwise comparable with E1), flow as sparse
  correspondences, all in the repo's `outputs/` on E: (about 65 GB of 129 GB free).
- **D-A8 scope:** KITTI only until T10. A second dataset (needed for a top venue, for example
  DDAD or nuScenes) is decided after E-A4.

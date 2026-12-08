# Blueprint A: observation model, observability and E-A0 (T2)

Status: **official record** = clean re-run at commit 0069448,
`outputs/20261208-140847_e_a0_observability` (dirty: false). It is byte-identical to the
preliminary dirty-tree run `outputs/20261208-135228_e_a0_observability` in every CSV,
`input_sha256.json` and `summary.json` (except runtime). Plan: `docs/blueprint_a_plan.md` v2,
Sections 2, 5 (E-A0) and 8 (T2).

Notation (D-A10): this document derives in the E1 code names a (scale) and b (shift) of
`raw = a / Z + b`; the M5 state uses **γ ≡ a** and **δ ≡ b**.

Labels: **[verified-sym]** checked symbolically (sympy, `tests/test_observability.py`);
**[verified-num]** checked numerically on synthetic data (unit tests or the E-A0 run);
**[assumption]** modelling choice not checked against data; **[measured]** from development
drive 0005 data, GT-free.

---

## 1. Code delivered

| Module | Content | Tests |
|---|---|---|
| `geometry/plane.py` | `n(φ, ψ) = (sin ψ cos φ, cos ψ cos φ, sin φ)`, `g = n / H`, `1/Z = gᵀr`, horizon line `l = K⁻ᵀg`, rays | `tests/test_plane.py`: equals `anchors.camera_z_depth` at ψ = 0 to 1e-12 (relative); independent forward model; round trips; roll sign; horizon equals `anchors.horizon_row` |
| `geometry/depth_plane_fit.py` | `fit_raw_plane` (Huber, 3 regressors, L1 start, sandwich covariance), `road_samples`, `decompose_b0` (P3, M2), `solve_ab_given_n` / `solve_ab_given_pitch_roll` (P5), `shift_bias_b0` (P1), analytic Jacobians | `tests/test_depth_plane_fit.py`: noise-free recovery, outliers, covariance vs Monte Carlo, P1 formula, Jacobians vs finite differences |
| `geometry/homography.py` | `G = R + t nᵀ` (t = T/H), conditioned DLT, seeded RANSAC, SVD decomposition (Ma et al. Alg. 5.2), disambiguation (positive depth, largest n_y), Huber Gauss–Newton on (R, t, φ, ψ) with analytic Jacobian and covariance, flags `small_translation`, degenerate → None | `tests/test_homography.py`: noise-free recovery to 1e-10, transfer Jacobian vs finite differences, RANSAC with 20 % outliers, covariance vs Monte Carlo, pure rotation, small translation |
| `geometry/triangulation.py` | two-view depths with known (R, T), cheirality, parallax angle | `tests/test_triangulation.py` |
| `analysis/observability.py` | measurement blocks `road_raw`, `road_flow`, `static_flow`, `static_raw0`, `static_raw1` with analytic Jacobians; rank with column scaling; null-space checks; Fisher (independent and Matérn-3/2 correlated noise); Cramér–Rao stds | `tests/test_observability.py`: every block's Jacobian vs central differences; ranks of P1–P8; sympy rank and null vectors; correlated-Fisher limits |
| `scripts/run_observability.py` + `configs/experiments/e_a0_observability.yaml` | E-A0 entry point (manifest, input hashes, provenance of both input runs) | — |

Interface note for T5 (E-A1): M2 is `road_samples` → `fit_raw_plane` → `decompose_b0(c, H)`.
For HA1b, `shift_bias_b0(a, b, φ, ψ, H)` gives the exact and first-order P1 bias.

---

## 2. Observation model and statements P1–P9

Notation as in plan Section 2.1. Ray `r = (x̄, ȳ, 1)`, plane `nᵀX = H`, `g = n/H`,
`1/Z = gᵀr`. Motion `X_t = R X_{t−1} + T`. DA V2 raw output `raw = a/Z + b`.

**Roll convention (new, fixes plan Section 2.1 which left it open):** positive ψ means that on
one image row the road to the right of the principal point is nearer (`g_x > 0`).

### 2.1 Spatial road term
`raw = cᵀr` with `c = a g + b e_z`. Three numbers for five unknowns (a, b, φ, ψ, H).

- **P1 (pitch–shift).** [verified-sym, verified-num] The Jacobian `∂c/∂(a, b, φ, ψ, H)` has
  rank 3. Its null space contains the direction `(da, db, dφ) = (a tan φ, −(a tan φ sin φ +
  a cos φ)/H, 1)` (at ψ = 0) and the P2 direction below. With H known the rank is still 3 of
  4: pitch and shift are confounded.
- **P1 bias of M2.** [verified-sym] If `decompose_b0` assumes b = 0 while the truth has b,
  then to first order in `η = H b / a` (zero roll): `Δ(sin φ) = η cos²φ`, i.e.
  `Δφ ≈ η cos φ ≈ H b / a`. The plan's formula `Δ(sin φ) ≈ H b/a` is this result for small φ.
  The exact value is in `shift_bias_b0`.
- **P2 (scale–height).** [verified-sym, verified-num] `(a, H) → k(a, H)` leaves c unchanged.
  In every measurement set the null direction `(a, H, T, a1) → k(·)`, `ρ → ρ/k` remains.
- **P3.** [verified-num] With b = 0 and H known: `n = c/|c|`, `a = H|c|`; exact recovery in E-A0 S1.

### 2.2 Temporal flow term
- Road homography `G = R + T gᵀ = R + t nᵀ`, `t = T/H` [verified-sym].
- **P4.** [verified-num] Road flow alone: rank 8 of 9 for (R, T, φ, ψ, H); with H known
  rank 8 of 8. Decomposition + disambiguation recovers R, t and n exactly (S1).
- **P5.** [verified-num] Road term + flow, H known: rank 10 of 10, all of (a, b, φ, ψ, R, T)
  identifiable. With H free: rank 10 of 11 (P2).
- **P6.** [verified-num] T = 0 (stopped) or pure rotation: flow-only rank drops to 6 (n
  unobservable); road + flow back to 10 − 1 (P1 returns).
- **P7.** Static points: adding `static_flow` + `static_raw0` keeps full rank with H known;
  their effect on the precision of b is quantified in Section 4 (S5).
- **P8.** [verified-num] Static points without any road term (flow + raw in both frames,
  per-frame (a, b)): rank = n_params − 1; the missing direction is the global scale (a, a1,
  T, 1/ρ). The relative scale a1/a0 and both shifts are observable; the absolute scale is not
  (the drift of P8).
- **P9** (speed sensor, `odo_*`) is not analysed in E-A0: it adds |T| as a measurement and
  removes the P2 direction by construction.

---

## 3. E-A0 design

Config `configs/experiments/e_a0_observability.yaml` (version 2; the version-1 change note
in its header). Sections:

- **S1** noise-free recovery: 48 synthetic configurations (pitch −0.5/1/2°, roll 0/0.5°,
  b 0/0.05, speed 5/15 m/s, yaw 0/1° per frame), idealized road grid; the actual estimators
  (`fit_raw_plane`, `estimate_plane_motion`, `solve_ab_given_pitch_roll`, `decompose_b0`,
  `triangulate`). Pass if all absolute errors < 1e-8 and relative errors < 1e-8 (declared).
- **S2** P1 bias on fitted data vs the closed form, for b/a at the E1 oracle median, p25, p75
  and the E1 anchor-affine median (−0.0015 1/m).
- **S3** GT-free noise model on development drive 0005 (D-A1): for every frame, Huber plane
  fit of raw on the road mask (stride 1), residual scale `σ/â` (â = H|c|), and the
  residual autocorrelation along rows and columns with a Matérn-3/2 fit.
- **S4** Jacobian ranks (P1–P8) on an idealized grid and on a real 0005 road layout.
- **S5** Cramér–Rao stds of b and φ for every 0005 frame's road layout (synthetic truth:
  φ = 1°, ψ = 0, H = 1.65 m, a and b = E1 oracle medians, yaw 0.2°/frame, 200 static wall
  points [assumption]), speeds 2/5/10/20 m/s, flow noise 0.5/1 px [assumption], noise
  conditions `iid_s4`, `corr_raw_s8`, `corr_all_s8`. Primary (declared before any S5 number):
  `road_plus_flow`, `corr_all_s8`, 10 m/s, 1 px.
- **S6** Monte Carlo of the actual estimators against the Cramér–Rao numbers (frame 77,
  200 trials, `iid_s4` and `corr_all_s8`).

Inputs and provenance: Phase 0 clean L3 candidate run (0005 raw output and masks), E1 clean
H2/H3 run (oracle a, b), KITTI 09_26 calibration; all hashed in `input_sha256.json`, both input
run manifests hashed in `manifest.json`.

---

## 4. Results

Official run: `outputs/20261208-140847_e_a0_observability` (clean, 0069448, config
version 2); identical to the preliminary run `outputs/20261208-135228_e_a0_observability`.
An earlier run, `outputs/20261208-134635_e_a0_observability`, failed in S5 (version 1, see config header); its S1/S2/S4 numbers are identical to the run
below. Synthetic truth: a = 46.19, b = −0.152 (E1 oracle medians, 657 frames).

### 4.1 E1 oracle reference (kill-criterion input) [from E1 output]
`oracle_affine_huber` on road pixels, monodepth2 GT, 657 frames: median |b| = **0.184**,
median b/a = **−0.0034 1/m** (p25 −0.0058, p75 −0.0005), median |b/a| = 0.0040 1/m.
Note: the plan's −0.0015 1/m (Section 2.2) is the *anchor-fitted* affine median, not the
oracle; with the oracle median the predicted P1 pitch bias of M2 is −0.32°, not −0.14°.

### 4.2 S1 noise-free recovery: **passed** [verified-num]
48 configurations; max errors: pitch 5.4e−15 rad, roll 2.8e−16, R 1.6e−15, t 1.2e−15,
b 1.5e−13, relative a 2.0e−15, relative triangulated depth 1.1e−11; M2 (b = 0) pitch
3.2e−16. All below the declared 1e−8.

### 4.3 S2 P1 bias [verified-num]
Fitted `decompose_b0` pitch bias equals the exact closed form to 1.3e−14°. For b/a =
−0.0034 / −0.0058 / −0.0005 / −0.0015 1/m: bias −0.320° / −0.552° / −0.050° / −0.142°.
The first-order formula is within 0.0003° of exact for φ ≤ 2°.

### 4.4 S3 noise model on 0005 [measured, GT-free]
153 of 154 frames (one with < 2000 road pixels). Raw-plane residual scale
σ/â median **5.2e−4 1/m** (p25 4.1e−4, p75 7.0e−4), i.e. σ_raw = 0.024 at a = 46.2.
The residual is **spatially correlated**: correlation 0.98 at 10 px, ≈ 0.5 at 80 px (rows)
and ≈ 40–60 px (columns), negative lobes beyond. Matérn-3/2 lengths: ℓ_h median **76 px**
(p25 54, p75 96), ℓ_v **39 px** (p25 32, p75 78). The residual is therefore mostly smooth
non-planarity / model error, not pixel noise; an i.i.d. Fisher analysis is optimistic by
roughly an order of magnitude.

### 4.5 S4 ranks: **30 / 30 as predicted** [verified-num]
On the idealized grid and on a real 0005 road layout (frame 77, stride 8): P1/P2 road 3/5,
P1 with H 3/4, P3 3/3, P4 8/9 and 8/8, P5 10/11 and 10/10, P6 still 6/8 (flow) and 9/10
(road + flow), P6 pure rotation 9/10, P7 210/210, P8 209/210, all blocks 212/213 and 212/212.
The predicted null directions (scale P2, pitch–shift P1) lie in the computed null spaces.

### 4.6 S5 Cramér–Rao standard deviations, one frame pair [derived from measured noise + assumptions]
Medians over 153 frames; σ_flow = 1 px; yaw 0.2°/frame.

| Config (H known) | Noise | 2 m/s std b / std φ | 10 m/s std b / std φ | 20 m/s std b / std φ |
|---|---|---|---|---|
| road only, b = 0 (M2) | iid_s4 | — / 0.004° | — / 0.006° | — / 0.008° |
| road only, b = 0 (M2) | corr (s8) | — / 0.053° | — / 0.061° | — / 0.070° |
| flow only | iid_s4 | — / 0.34° | — / 0.084° | — / 0.053° |
| flow only | corr_raw_s8 (flow iid) | — / 0.70° | — / 0.17° | — / 0.11° |
| flow only | corr_all_s8 | — / 2.94° | — / 0.63° | — / 0.33° |
| road + flow (P5) | iid_s4 | 0.162 / 0.33° | 0.039 / 0.080° | 0.026 / 0.052° |
| road + flow (P5) | corr_raw_s8 | 0.333 / 0.68° | 0.085 / 0.17° | 0.062 / 0.11° |
| road + flow (P5) | **corr_all_s8 (primary)** | 1.40 / 2.86° | **0.302** / 0.62° | 0.157 / 0.32° |
| road + flow + 200 static points (P7) | iid_s4 | 0.068 / 0.14° | 0.014 / 0.029° | 0.008 / 0.017° |
| road + flow + 200 static points (P7) | corr_all_s8 | 0.172 / 0.35° | 0.037 / 0.095° | 0.022 / 0.076° |

At σ_flow = 0.5 px, 10 m/s: road + flow 0.152 (corr_all), 0.049 (corr_raw), 0.020 (iid);
with static points 0.020 / 0.015 / 0.007. Full table: `s5_fisher_summary.csv`.

Observations:
- M2's statistical pitch spread (0.05–0.07° correlated) is far below its P1 bias at the oracle
  shift (−0.32°): **M2's pitch error should be dominated by the shift confound** (what HA1b
  tests).
- Flow-only pitch at 10 m/s: 0.08° (iid flow) to 0.63° (flow errors correlated like DA V2's
  residual). HA2's 0.3° threshold lies inside this range; the outcome depends on SEA-RAFT's
  error correlation (T7/T8), which is unmeasured.
- The precision of b is dominated by the flow-derived normal: std(b) ≈ (a/H)·std(sin φ_flow).

### 4.7 Kill criterion (plan Section 5) — **triggered for the primary number; applied (D-A10)**
Primary (declared before any S5 number): road + flow, corr_all_s8, 10 m/s, 1 px:
std(b) median **0.30 > typical |b| 0.18** (std(b)/a 0.0065 > |b/a| 0.0040). As written, the
rule says: drop the shift term from M5 before any test run; M5 becomes (a, φ, ψ).
Context for the decision (not a reason to override it silently):
- the margin depends on the flow-correlation assumption: with i.i.d. flow errors and
  correlated DA V2 errors std(b) = 0.085 (< 0.18); at 20 m/s 0.157;
- with 200 synthetic static points (P7) std(b) = 0.037 even in corr_all_s8, but those points
  are an optimistic assumption (no moving objects, synthetic wall layout);
- the number is per frame pair; a filter averaging over k pairs gains at most √k if b is
  constant and errors are independent between pairs, which the correlated DA residual
  (scene-dependent) may not satisfy.

### 4.8 S6 Monte Carlo of the actual estimators (frame 77, 200 trials, 10 m/s, 1 px)
| Noise | std b / CRB | std φ_flow / CRB | M2 pitch mean error (formula) |
|---|---|---|---|
| iid_s4 | 0.0241 / 0.0213 (1.13×) | 0.047° / 0.043° (1.11×) | −0.311° (−0.312°) |
| corr_all_s8 | 0.230 / 0.138 (1.66×) | 0.47° / 0.28° (1.68×) | −0.306° (−0.312°) |

The i.i.d. case validates the Fisher numbers (the Huber/GN estimators are within ≈ 13 % of
the bound). Under correlated noise the current estimators (which weight pixels as independent)
lose ≈ 1.7× against the GLS bound; the estimates stay unbiased (b mean −0.145 vs −0.152,
within the MC error of ±0.016). M2's pitch bias matches the P1 formula.

### 4.9 Assumptions and limits
- Flow noise level (0.5/1 px) and its spatial correlation are assumptions until T7/T8.
- DA V2 noise is modelled from the raw-plane residual of a dev drive; that residual includes
  real non-planarity of the road, so it mixes model error with network error.
- Static points: synthetic walls at 6–12 m lateral, 200 points, all static.
- Truth φ = 1°, ψ = 0, yaw 0.2°/frame; single frame pair; no temporal accumulation.

### 4.10 Decision
The user chose to apply the kill criterion as written (D-A10, `docs/decisions.md`): M5 v1
estimates (log γ, φ, ψ); the shift δ is not part of the filter state. E-A3 still tests the
shift on data.

# Blueprint A: related work and novelty memo (T1)

Status: draft, 2026-12-08. No code, no experiment. Written for work item T1 of
`docs/blueprint_a_plan.md` v2 (Section 8).

Verification labels used below:
- **[V-full]** the full text (arXiv HTML or PDF) was read for the points stated;
- **[V-abs]** only the abstract page / proceedings entry / project page was read;
- **[V-partial]** part of the full text was read; the unread part is named;
- **[U]** not verified in this session (from memory or from search-result snippets only).
  Every [U] item must be checked before it is cited in a paper.

"Absence" claims ("no work does X") are always **[U]**: they rest on the searches listed in
Section 6, not on an exhaustive survey.

---

## 1. What Blueprint A does (for comparison)

A training-free, causal (frame t uses frames ≤ t), probabilistic estimator that, for a
**frozen relative depth foundation model** (DA V2 vits, affine-invariant disparity
`raw = a/Z + b`), estimates per frame the scale `a`, the shift `b`, and the camera-to-road
pitch φ and roll ψ, from (i) a dense robust fit of `raw` on road pixels and (ii) the road
homography from optical flow (SEA-RAFT), fused by an iterated EKF. Camera height H is a fixed
prior (RGB-only) or estimated with vehicle speed (`odo_*`, M6). Plan Section 2 derives the
confounds P1 (pitch ↔ shift, single frame), P2 (scale ↔ height) and how flow breaks P1 (P5).

Comparison axes used in the tables: **E** = what is estimated; **TF** = training-free at test
time on a pretrained model (no gradient updates, no training of a new network);
**On** = online / causal over a video; **FM** = operates on a (depth) foundation model;
**Sens** = extra sensors or priors at test time.

---

## 2. Closest work by group

### 2.1 Ground-plane scale recovery in classical monocular VO

| Work | E | TF | On | FM | Sens / priors | Label |
|---|---|---|---|---|---|---|
| Kitt et al., ECMR 2011, "Monocular VO using a planar road model to solve scale ambiguity" | VO scale from tracked road features | yes (no learning) | yes | no | known mounting pose + planar road | [V-abs] |
| Song & Chandraker, CVPR 2014, "Robust scale estimation in real-time monocular SFM for autonomous driving" | ground plane `(n, h)` per frame from sparse features, **dense inter-frame stereo through the plane homography `G = R + t nᵀ / h`** (Eq. 6) and object boxes (pitch `n3 = sin θ`, Eq. 9); fused by a **Kalman filter with state `x = (nᵀ, h)ᵀ`, observation `(n1, n3, h)`** (Eqs. 3–4); per-frame observation covariances predicted by models **learned from training data** (Sec. 5) | partly (covariance models trained offline; no depth network) | yes | no | known H | [V-partial: abstract, Sec. 2–5 read via text search of the PDF; results not read] |
| Gräter, Schwarze & Lauer, IV 2015, "Robust scale estimation for monocular VO using SfM and vanishing points" | ground-plane orientation from vanishing points + SfM points, scale | yes | yes | no | known H | [V-abs] |
| Zhou, Dai & Li, IEEE T-ITS 21(2) 2020 (arXiv 1903.00912; conf. IV 2016) "Ground-plane-based absolute scale estimation for monocular VO" | scale from a ground homography of sparse features in a road ROI (KITTI: road from a pretrained road-benchmark model), motion and plane parameters decomposed separately ("divide and conquer") for numerical stability; "Kalman filter has been adopted to smooth the ground plane estimation" (normal and scale in the state, per summary) | yes | yes | no | known H | [V-partial: Sec. IV verbatim, rest summary] |
| Tian et al., arXiv 2101.05995 ("submitting to ICRA 2021"; acceptance not confirmed) "Accurate and robust scale recovery for monocular VO based on plane geometry" | plane from Delaunay triangles of sparse VO points, RANSAC, ~4-frame window, median + moving-average scale filter; pitch is *not* estimated (zero-pitch used only to select ground triangles, 5° tolerance) | yes | yes | no | known H | [V-full] |

What they share with Blueprint A: the road plane + known H fixes metric scale (our P2), and
the road homography between frames carries the plane normal and `T/H` (our P4). Zhou et al.
already state that ground-homography decomposition is numerically unstable and separate
motion from structure. Song & Chandraker (2014) already run a **Kalman filter on the ground
plane (n, h)** with a dense homography cue and per-frame adaptive observation covariances.
**Consequence for us:** P4 (flow-plane) and recursive filtering of the road plane are
classical and must be cited as such; neither is a contribution. What is new in M5 can only be
the coupling of that plane state with the depth model's (a, b). [U] The homography decomposition itself
(Faugeras & Lustman 1988; Malis & Vargas 2007 report) should be cited from the originals.

What they do not do: there is no dense depth network, so there is no depth-model scale/shift
to estimate, and no question of how a learned affine-invariant output interacts with
pitch. Their scale is the VO translation scale, not a depth-map calibration.

### 2.2 Ground plane / camera height for learned monocular depth (training-time)

| Work | E | TF | On | FM | Sens / priors | Label |
|---|---|---|---|---|---|---|
| Xue et al. (DNet), IROS 2020, arXiv 2004.05560 | per-point ground normals → camera height (median) → scale of a self-supervised net | scale step is test-time; the net is trained | no (per frame) | no | known H | [V-abs] |
| Wagstaff & Kelly, IROS 2021 (arXiv 2009.03787, comments field) "Self-supervised scale recovery for monocular depth and egomotion" | training loss (Eqs. 16–17) tying plane-fit camera height to known H → metric depth/egomotion; "camera height only (and only at training time)" (Sec. IV-A); no test-time scale step | no (training) | no | no | known H (training) | [V-full for these points] |
| Elazab et al. (MonoPP), WACV 2025, arXiv 2411.19717 | planar-parallax self-supervision for metric depth; planar-parallax module "used only during training"; single frame at test time | no | no | no | camera height prior (mounting position) | [V-partial] |
| Yang et al. (GEDepth), ICCV 2023, arXiv 2309.09975 | ground-depth embedding from given K, R, T, h (Eq. 5); "adaptive" mode predicts a per-pixel ground **slope** map (Eqs. 6–8); pitch is not estimated, it only enters through the given R | no | no | no | known extrinsics and h | [V-partial] |
| Kinoshita & Nishino (FUMET), ECCV 2024, arXiv 2312.04530 "Camera height doesn't change" | metric depth training from car-size priors → per-frame camera height, constant over a sequence (median) | no (training) | no | no (trains a depth net; FM use not checked [U]) | car-size prior, no H needed | [V-abs] |
| Cecille et al. (GroCo), ECCV 2024, arXiv 2409.14850 | ground-constraint losses + ground attention for metric self-supervised depth | no | no | no | known H, pitch (training) [U for pitch] | [V-abs] |
| Koledić et al. (GVDepth), ICCV 2025, arXiv 2412.06080 | metric depth by probabilistic fusion (Eq. 4) of object-size cue and vertical-image-position (ground) cue, each with predicted uncertainty | no (supervised, 150k steps) | no (single frame) | no (ConvNeXt-L) | **requires (f_y, c_y, h, θ)**; h and pitch θ calibrated **offline per dataset** from GT depth + RANSAC (App. L, read as summary) | [V-partial] |
| Elazab et al. (Gamma-from-Mono), arXiv 2512.04303 (3DV 2026 per search snippet, not confirmed on the paper page) | per-pixel γ (height/depth) + one global road normal per frame; metric depth `d = h_c / (γ + N·K⁻¹p)` (Eq. 5) | no (self-supervised, LiteMono-8M) | no (single-frame inference; neighbours used in training) | no (FMs only as baselines) | known h_c | [V-partial: last ~12k chars, ablation, limitations not read] |

Relevance: these show that (a) camera height is the standard metric anchor, (b) pitch matters
enough that GVDepth needs it as input and Gamma-from-Mono predicts a road normal per frame, and
(c) both GVDepth and Gamma-from-Mono are **trained** models with **single-frame** inference.
GVDepth's offline per-dataset (h, θ) calibration from GT is exactly the quantity whose
per-date variation E1 measured (F1, F2: pitch −0.04° to +1.77° across KITTI dates). This
supports our motivation; it is not a result about their method.

### 2.3 Test-time road-plane calibration of a pretrained depth network (closest to M2)

| Work | E | TF | On | FM | Sens / priors | Label |
|---|---|---|---|---|---|---|
| McCraith, Neumann & Vedaldi, "Calibrating self-supervised monocular depth estimation", arXiv 2009.07714; NeurIPS 2020 ML4AD workshop (listed on ml4ad.github.io/2020) | per image: road pitch and roll by LMedS plane fit to the **depth** map (Sec. 3.3), scale `α = c/h` (Eq. 5); **scale-only**, no shift | **yes** (Monodepth2 pretrained) | no (per frame; no temporal use described) | no (Monodepth2) | known h | [V-full for these points] |
| Mizlish & Ben-Moshe, "Seeing to drive on a single board", arXiv 2611.32718 (preprint, 24 Nov 2026) | indoor robot; treats a distilled DA V2 student's output as **`d = a/Z + b` with "unknown, drifting a and b"** (Sec. VI); metric depth from camera height and a per-row floor disparity profile, `Z = Z_floor(v)(f(v) − b)/(d − b)`; floor depth `Z_floor(v) = f_y h / (v − c_y)` "for a level camera" (Eq. 2); pitch measured (3.8°) "but not applied onboard" (Sec. XI, summary); scale smoothing tested offline only | metric step yes; the student network is trained (distillation) | no online pitch; no filter in the method (summary) | yes (DA V2-L teacher) | known h, level camera | [V-partial: ~60 % verbatim, rest summary] |
| Li, PhD thesis "Monocular depth estimation based on ground geometry", Univ. Bologna 2025 (sup. Mattoccia, Poggi), Ch. 3 "Zero-shot metric depth estimation for static scenes" | **fixed surveillance camera**: true ground normal from "people probes" (a walking person's foot position and pixel height, Eq. 3.3, least squares); predicted ground normal by least-squares plane fit to DPT **depth** on a manually drawn ground area (Eqs. 3.4–3.5); depth re-sampled onto the true plane (Eqs. 3.6–3.8); metric scale from known camera height via the nearest bottom-centre ground point (Eqs. 3.9–3.12). **Scale only**: "utilizes only a scale factor without considering the offset" (printed p. 41) | **no**: DPT is first fine-tuned on pseudo labels (Sec. 3.2.1, Tab. 3.1: 20 epochs, lr 1e-5); scale step itself is training-free | no (static scene; probe track collected over frames, then fixed) | partly (DPT / MiDaS family) | known camera height + person probes | [V-full for Ch. 3, Sec. 3.1–3.2; Sec. 3.3 results not read] |

Li's thesis observes (Fig. 3.3, printed p. 31) that predicted and real ground point clouds are
related by a non-linear mapping, so "a simple scale factor is inadequate", but it does not
model a shift, does not estimate pitch online, has no temporal component and no analysis of a
pitch–shift confound (checked by reading Sec. 1.6, 3.1–3.2 and a text search of the whole
thesis for pitch / shift / offset / Kalman / observability). It cites McCraith et al. [118]
and GEDepth (ICCV 2023) [199]. Its setting (static camera, probes, fine-tuning) is further
from ours than McCraith et al.

**McCraith et al. is the closest prior work to our M2 (depth-plane, one frame).** M2 differs in three
points only: the model output is an affine-invariant **disparity** (DA V2), the plane is fit
in inverse depth (`raw = c·r`, linear), and we state the pitch–shift confound P1. M2 alone is
therefore **not novel**; it must cite McCraith et al. and be described as "depth-plane
calibration in the spirit of McCraith et al., applied to an affine-invariant FM". A
McCraith-style row (M2-McC: plane fit in depth space, LMedS, scale-only) runs next to M2 in
E-A1, so the difference from inverse-depth fitting is measured, not asserted (D-A9, accepted
2026-12-08).

### 2.4 Online pitch / road-normal estimation

| Work | E | TF | On | FM | Sens / priors | Label |
|---|---|---|---|---|---|---|
| Lee et al., arXiv 2008.03722, "Online extrinsic camera calibration for temporally consistent IPM using lane boundary observations with a lane width prior" | pitch, yaw from lane vanishing point; roll and H from lane-width prior; EKF over time | yes (lane net trained) | yes | no | lane-width prior, parallel lanes, flat road | [V-abs] |
| Zhang et al., Sensors 2022, arXiv 2212.04224, "Towards accurate ground plane normal estimation from ego-motion" | ground normal (pitch, roll) in real time by an invariant EKF; "only uses odometry as input" (monocular ORB-SLAM2 or IMU-only AI-IMU, Sec. 5.1); no depth network; Table 1 (KITTI odometry 00–09): pitch variation mean 1.15 (std 0.27), roll 0.98 (std 0.26), degrees per text; LiDAR plane used only as GT | yes | yes (frame-by-frame filter; causality not stated) | no | odometry input | [V-full for these points] |
| Hogan, Sistu & Eising, IMVIP 2023, arXiv 2308.08495, "Self-supervised online camera calibration for automated driving and parking" | intrinsics and extrinsics "in real time" by a self-supervised deep network | no (trained) | yes | no | — | [V-abs] |
| Hirano et al., arXiv 2303.05192, "Virtual inverse perspective mapping for simultaneous pose and motion estimation" | camera-to-ground pose from two consecutive frames via virtual IPM in bundle adjustment; ≈ 1° pitch/roll mean error | yes | yes | no | flat ground | [V-abs] |
| Heidelberg thesis on Kalman filtering of ego-motion + road homography (search hit only) | road homography + ego-motion in one filter | yes | yes | no | — | [U] |

Relevance: online pitch from road geometry/flow is established; ≈ 1° pitch oscillation is
reported independently, which matches the size of the KITTI per-date pitch spread in F2.
These works never couple pitch with a **depth model's** scale/shift. Our flow-plane term
(M4) is a re-implementation of this family and is a baseline, not a contribution.

### 2.5 Online / test-time adaptation and test-time metric scale for depth models

| Work | E | TF | On | FM | Sens / priors | Label |
|---|---|---|---|---|---|---|
| Kuznietsov, Proesmans & Van Gool (CoMoDA), WACV 2021 | continuous self-supervised **fine-tuning** of a pretrained depth net on the test video, with a replay buffer | **no** (gradient updates at test time) | yes | no | optional velocity input ("possible to run the adaptation without velocity supervision", code README); scale source in the paper not checked (paper PDF refused, HTTP 403) [U] | [V-abs + README] |
| Li et al., ICRA 2023, source-free test-time adaptation for depth from monocular video (search snippet) | online adaptation without velocity supervision | no | yes | no | — | [U] |
| Zhao et al. (Metric from Human), NeurIPS 2024 | test-time metric scale from humans painted into the image + HMR size | yes (no training of the depth model; uses generative/HMR models) | no (per image) | yes | human-size prior | [V-abs] |
| Han et al. (PTC-Depth), CVPR 2026, arXiv 2604.01791 | **per-pixel scale field** of a relative FM (DA V2 rel in Table 1) from flow triangulation, recursive Bayesian (Kalman-type, χ² gate, capped gain) update; shift handled piecewise by superpixel scale consolidation, not as an affine term | appears yes (frozen not confirmed) | yes (recursive, warps previous posterior) | **yes** | **needs metric baseline from wheel odometry or GPS** | [V-partial: Sec. 1–4.3 verbatim; tables 2/4 and supplement only summarized] |
| Yang et al. (UniMetric), arXiv 2610.16945, technical report | one sequence-level scale for geometry FMs from VLM object-height intervals measured along the support-surface normal | yes | no (sequence-level; batch inferred) | yes | VLM size priors | [V-abs] |
| Zhang et al. (MTDv2, "The Midas Touch for Metric Depth"), arXiv 2610.16749 | metric depth from sparse metric observations; has a learnable refinement | not fully | — | yes | sparse metric observations | [V-abs] |

Relevance: **PTC-Depth is the closest work to M5/M6 in mechanics** (frozen relative FM,
optical flow, recursive Bayesian scale with χ² gating). Differences, from the parts read:
PTC-Depth needs an external metric baseline (wheel odometry / GPS) and has no RGB-only
metric mode in the text read; it estimates a per-pixel scale field, not (a, b, φ, ψ); it does
not use the road plane or estimate pitch. Our M6 (`odo_*`, with OXTS speed) is in PTC-Depth's
sensor regime and must be compared with it at least in discussion; the RGB-only M5 is not.
CoMoDA is online but trains the network; Blueprint A has no gradient updates.

Also cited as background (not re-checked in this session, [U]): MiDaS (Ranftl et al., TPAMI
2022) for affine-invariant inverse-depth training and scale-and-shift alignment;
Depth Anything V2 (Yang et al., NeurIPS 2024); metric FMs UniDepthV2, MoGe-2, Depth Pro,
Metric3D v2 (E1 reference rows; training data recorded in `docs/fm_training_data.md`).

---

## 3. Pitch–scale (–shift) observability: what is known

- Classical VO (2.1): scale is observable only through the known H and the ground plane;
  this is our P2, standard and not a contribution. [V-abs for the works above]
- Road homography → normal and `T/H`, degenerate for small |T| and pure rotation: standard
  two-view geometry (our P4, P6). [U: cite Faugeras & Lustman 1988, Malis & Vargas 2007,
  Hartley & Zisserman]
- McCraith et al. estimate pitch and roll from a depth-space plane fit but with a scale-only
  model, so the pitch–shift confound does not arise in their formulation. [V-full]
- Gamma-from-Mono notes that an error in h_c is a global scale factor (search summary of
  their text; matches our P2). [U for exact wording]
- **Not found:** an analysis of what a single frame of road pixels can identify when the depth
  model is affine-invariant in disparity (our P1: φ and b enter only through one intercept,
  bias `Δ(sin φ) ≈ H·b/a`), or of how a flow homography removes that confound (P5), or of the
  precision limit of b from the narrow road ȳ range (P7, our F3 finding). The searches in
  Section 6 did not return such a paper. Li's thesis (Section 2.3, read for Ch. 3) notes that
  scale alone does not align predicted and real ground but stays scale-only and does not
  analyse the confound. **[U: absence claim]**
- **Related results that narrow C1 (second-round search, 2026-12-08):**
  - Yu, Liu, Pautrat, Pollefeys & Larsson, CVPR 2025 (Highlight), arXiv 2501.05446,
    "Relative pose estimation through affine corrections of monocular depth priors": with
    two views and depth priors, minimal solvers estimate one scale α and **two shifts
    β1, β2** jointly with relative pose (Eq. 4; 3-point calibrated solver, Sec. 4.1);
    empirically, modelling the shift helps when |β| > 10 % of the median depth prior
    (Sec. 5.3, summary). No ground plane, no camera height, no metric scale.
    [V-partial: ~40 % verbatim]
    **Consequence:** "two views make the shift of an affine depth prior identifiable" is
    known. Our P5 (flow fixes the plane normal, then b follows from the road intercept) and
    P7 (precision of b) are specific to the road-plane + known-H setting and must be stated
    as such, citing this paper.
  - Mizlish & Ben-Moshe, arXiv 2611.32718 (Section 2.3): already writes the FM output as
    `d = a/Z + b` and makes it metric from the floor and h, assuming a level camera; it
    names the uncorrected 3.8° mount as the prime suspect for a residual error but does not
    model or analyse a pitch–shift interaction (summary). This is the closest formulation
    to our P1 setting found so far; it supports, rather than pre-empts, C1.
  - MoGe (arXiv 2410.19115) recovers focal length and a z-shift of an affine-invariant
    point map from the map itself [U: snippet only]. Not ground-plane based.
  - No paper found that relates camera pitch to the disparity shift of a relative depth
    model through the road plane.

---

## 4. Claimed contributions (each tied to an E-A experiment)

Labels: these are **claims to be tested**, not results. Each is withdrawn or narrowed if its
experiment fails under the pre-declared rule (plan Section 5).

**C1. Identifiability of FM calibration from road geometry.** For an affine-invariant
(disparity) depth foundation model, a single frame of road pixels confounds camera pitch with
the model's shift (P1) and scale with camera height (P2); the road homography from optical
flow removes the pitch–shift confound (P5), with a computable precision limit for the shift
(P7).
- Tests: E-A0 (Jacobian rank, Fisher std of b and φ on synthetic scenes); E-A1 HA1b (does
  the per-frame M2 pitch error follow `H·b/a`?); E-A3 (does the shift become useful once pitch
  comes from flow?).
- Distinct from: McCraith et al. and Li (thesis) (scale-only, depth space, no shift);
  Mizlish & Ben-Moshe (affine disparity + floor + h, but level camera, no pitch–shift
  analysis); Yu et al. CVPR 2025 (two-view shift identifiability without ground plane or
  metric scale); classical VO (no depth model). Novelty rests on the [U] absence claim in
  Section 3; the two-view part of C1 must be presented as a specialisation of known
  two-view results to the road plane with known H.
- If HA1b fails: C1 is narrowed to the synthetic analysis plus "the error is not mainly the
  shift"; if E-A0's kill criterion triggers, the shift part of C1 becomes a negative result
  (b is not estimable from these cues), which is still reportable.

**C2. A training-free, causal, probabilistic self-calibration of a frozen depth FM.** One
recursive estimator of (scale, shift, pitch, roll) from a dense road term and a flow-plane
term, with a χ² gate instead of a hand-written HOLD state machine, RGB-only given H.
- Tests: E-A4 HA4a/HA4b (M5 vs M0, M1 HOLD, M3 smoothed M2, O1 oracles); E-A5 HA5 (drift,
  and M5 −road drifts); E-A7 ablations.
- Distinct from: GVDepth, Gamma-from-Mono, FUMET, GroCo, Wagstaff & Kelly (trained, single
  frame, and GVDepth needs offline (h, θ)); CoMoDA (online but fine-tunes); McCraith et al.
  (per frame, no temporal model); PTC-Depth (needs odometry/GPS for metric scale, no road
  plane, no pitch); online-pitch methods (no depth model).
- Risk: each ingredient exists separately (road-plane calibration: McCraith; flow-plane and
  a Kalman filter on the ground plane with adaptive covariances: Song & Chandraker 2014,
  Zhou et al. 2020; recursive FM scale with χ² gating: PTC-Depth). The only new element is
  the joint state with the FM's (a, b). C2 is a systems claim and will be judged on
  E-A4/E-A5 margins and on the HOLD and M3 baselines being strong. If HA4b fails, C2 is not
  claimed.

**C3. Calibrated uncertainty for metric scale and pitch.** The filter's 1σ/2σ intervals for
log a and φ are calibrated against LiDAR oracles.
- Test: E-A6 HA6 (2σ coverage in [0.85, 0.99]); mean NEES.
- Distinct from: GVDepth (per-pixel predicted uncertainty for fusion, not calibrated
  extrinsic/scale uncertainty — calibration of their uncertainty not checked [U]);
  PTC-Depth (per-pixel scale variance; calibration not checked [U]).
- If HA6 fails, "probabilistic" is dropped from the title claim (plan Section 4.3 already
  says a probabilistic claim needs this).

Not claimed: the flow-plane estimator (M4) itself, ground-plane scale recovery with known H,
depth-plane pitch for a single frame (M2), and the use of OXTS speed (M6, sensor-assisted
variant, PTC-Depth regime).

---

## 5. Consequences for the plan (proposals, not applied)

1. **Baseline row from McCraith et al.** in E-A1 (depth-space LMedS plane, scale-only).
   **Accepted by the user on 2026-12-08 as D-A9** (`docs/decisions.md`); added to the plan as
   M2-McC (Sections 3 and 5).
2. **M6 positioning:** discuss PTC-Depth as the closest sensor-assisted method. Running it
   is optional (code availability not checked [U]).
3. **Second dataset (D-A8):** Gamma-from-Mono reports RSRD; GVDepth reports five driving
   datasets. A KITTI-only paper would be compared against these; this strengthens the case
   for a second dataset after E-A4.
4. Before writing the paper: resolve every remaining [U] item (CoMoDA scale source; PTC-Depth
   Tables 2/4 and supplement; Kitt 2011, Gräter 2015, DNet, FUMET, GroCo, Lee 2020 full
   texts; MoGe shift recovery; homography-decomposition originals), and repeat the absence
   search of Section 3 shortly before submission (the field moves: two relevant preprints
   appeared in Oct–Nov 2026).
5. **M5 framing:** because a Kalman filter on the ground plane (n, h) with a homography cue
   is in Song & Chandraker 2014, M5 should be presented as "extending the classical
   ground-plane filter state with the FM's (a, b)", with Song & Chandraker as the explicit
   ancestor, not as a new filter design.

---

## 6. Search log (2026-12-08)

Web searches (standard/extended) for: arXiv 2101.05995; arXiv 2512.04303; GVDepth;
FUMET; Song & Chandraker 2014; Wagstaff & Kelly; CoMoDA; ground-plane absolute scale VO
(Zhou et al.); online pitch estimation with homography / vanishing point / Kalman filter;
test-time scale alignment of depth FMs with ground plane; GroCo; Kitt et al. 2011; DNet;
lane-based online extrinsic calibration; Metric from Human; self-calibration of camera
height and pitch from relative depth; Gräter et al. 2015; DA + road plane + flow 2026;
affine-invariant shift and ground-plane observability; online test-time adaptation of depth;
pitch from ground homography and optical flow; arXiv 2212.04224; arXiv 2303.05192.

Full or partial texts read: arXiv 2009.07714v2, 2412.06080v2, 2512.04303v1, 2101.05995v2,
2604.01791v1 (Sec. 1–4.3); abstract pages of 2610.16945, 2610.16749; ml4ad.github.io/2020.

Li Huan PhD thesis (amsdottorato.unibo.it eprint 12061; PDF supplied by the user on
2026-12-08, 93 pages): text extracted with pypdf; Sec. 1.6, 3.1–3.2 read; whole text searched
for pitch / shift / offset / Kalman / observability / venues. Sec. 3.3 (results) and Ch. 4
(self-supervised ground propagation for moving objects, not relevant to C1) not read.
Second round (2026-12-08, after the thesis): searches for affine-invariant shift + pitch /
horizon confound; 2026 training-free road-plane metric scale; GEDepth; online height/pitch
self-calibration with FMs and flow. Texts read: arXiv 2611.32718 (~60 % verbatim),
2411.19717, 2501.05446v3, 2309.09975 (each ~40 % verbatim, rest summary), 2212.04224v1,
2009.03787v5, 1903.00912v1 (Sec. IV verbatim), abstract of 2308.08495, CoMoDA code README.
Song & Chandraker 2014: PDF from cseweb.ucsd.edu, text extracted locally with pypdf and
searched (abstract, Sec. 2–5). Refused (HTTP 403): the CVF copies of CoMoDA and Song &
Chandraker.
Not searched yet: McCraith et al. follow-ups; works citing GVDepth and Gamma-from-Mono in 2026.

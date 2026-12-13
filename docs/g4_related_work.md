# G4 literature check: uncertainty, failure prediction, runtime monitoring and conformal prediction for monocular (metric) depth

Status: literature only (D-A19d). No code, no experiment, no GPU, no data download.
Date: 2026-12-12. Complements `docs/blueprint_a_related_work.md` (T1, ground-plane scale
recovery and test-time calibration) and `docs/literature/lit_scan_20261210.md` (G1–G3, metric
FM protocol, extrinsic correction, video). Entries already covered there are not repeated
unless G4 read something new in them.

Question under test (`docs/research_statement.md` Section 3, working hypothesis):

> Without ground truth at test time, can independent geometric and consistency signals tell
> whether a monocular metric-depth estimate for a given frame can be trusted, with
> statistically valid guarantees?

Our evidence so far (V0, `docs/v0_verifier_gate_results.md`, commit 29bd510): road-plane
signal S1 = |log s_F1| is NO_GO as a frame-level failure detector for UniDepthV2 RGB-only
(AUROC 0.629, CI 0.470–0.706), but reaches AUROC 0.80 (τ = 0.10) / 0.94 (q80) for Depth Pro + f;
UniDepthV2's own σ (S2) ranks frames in the wrong direction (AUROC 0.18–0.34); cross-model
disagreement S3 is the most consistent signal (AUROC 0.67–0.77 on all four models).

Labels (same as the 2026-12-10 scan):
- **[原文 / source]** stated in the paper (section / table given);
- **[推测 / inferred]** my inference, not tested;
- **[未核实 / unverified]** from a search snippet, an abstract, a survey table or memory only.
- Read scope: **full**, **partial** (named sections), **abstract**, **summary** (the reading
  tool truncated the HTML at about 40k characters; the rest came from a model-extracted summary
  and is treated as [未核实] where it matters).

Novelty-risk levels (for the E3 claim "test-time geometric / consistency signals predict
frame-level metric-depth failure of metric FMs, with risk control"):
**high** = already does (most of) it; **medium** = does a close variant or an essential
component, must be cited and compared; **low** = related background; **none**.

---

## 1. Summary of the verdict

| # | Work | What it does | Risk |
|---|---|---|---|
| 2.1 | Deng et al., calibration audit of feed-forward 3D confidence (2608.29705) | GT audit of native per-pixel confidence (DUSt3R…VGGT, + UniDepthV2), conformal refinements | **medium** |
| 2.2 | MonoCal (2611.19188) | label-free calibration of per-pixel σ via disagreement with a second network, KITTI | **medium** |
| 2.3 | DIMED (2611.20518) | per-image failure rate, scale vs structure, shared vs model-specific failures (GT-based) | **medium** (motivation; not a predictor) |
| 2.4 | From Depth to Safe Depth (2611.13769) | trained head on frozen DA V2 metric (ViT-S, Hypersim) + pixel-level split-conformal margin; indoor simulation only (full text read 2026-12-12) | **low-medium** (conformal + metric FM; no frame level, no real data) |
| 2.5 | Auditing latent-space monitors for AD (2609.30557) | post-hoc frame-level failure monitors (AUROC, selective risk) for map generation / planning | **medium** (template, other task) |
| 3.x | Pixel-level depth UQ (Poggi 2020, GrUMoDepth, Landgraf 2025, UfM*, Qu 2022, MonoProb, Hornauer OOD 2023) | per-pixel uncertainty, AUSE; median-aligned or not scale-separated | **low** |
| 4.x | Runtime monitoring (survey 2511.05982, Antonante 2021, FuzzRisk 2411.08060) | consistency-based monitors; none for depth scale via geometry | **low** |
| 5.x | Conformal (Angelopoulos 2022, Feldman 2022, conformal VO 2303.02207) | distribution-free intervals / risk control, generic | **low** (method we would use) |
| 6.x | Ground plane / camera height (2009.03787, GroCo, Gamma-from-Mono, ArticuSurDepth, FUMET) | plane / height used for **training or correction**, not for verification | **low** for verification (already medium for correction, T1) |

**No work found that** (a) uses the road plane or camera height as a **runtime verifier** of a
monocular depth estimate, (b) predicts **frame-level** failure of **metric depth foundation
models** from test-time signals with AUROC / risk–coverage, or (c) gives a conformal /
risk-controlled **frame acceptance rule** for monocular metric depth. [推测: absence in the
searches of Section 8, which are not exhaustive; Google Scholar, IEEE Xplore and venue
proceedings were not searched.]

The individual building blocks are all known: ground-plane scale recovery (T1), ensemble /
cross-network disagreement as uncertainty (MonoCal, ensembles), native FM confidence (UniDepthV2,
VGGT family), risk–coverage and conformal risk control. The novelty of E3 therefore rests on
the **combination, the frame-level formulation, and the empirical findings** (which signal works
for which model and condition), not on any new signal. Overall risk: **medium-low**, provided the
claims in Section 7 are used and the ones listed as "do not claim" are avoided.

---

## 2. Closest works (medium risk)

### 2.1 Deng, Cheng, Zeller, Cremers — "A Calibration Audit of Confidence in Feed-Forward 3D Reconstruction Models", arXiv 2608.29705 (v3, 10 Sep 2026)
- Read: summary (HTML v3, truncated). Venue not stated.
- Models: DUSt3R, MonST3R, MASt3R, CUT3R, St4RTrack, StreamVGGT, VGGT (Table 1); side tests on
  Marigold (ensemble disagreement) and **UniDepth v2** (Sec. 5.3) [原文].
- Signal: the native per-pixel confidence, read as σ̂ = α / C; audit needs GT; post-hoc power-law
  repair with two constants per backbone–dataset fitted on labelled target data [原文].
- Granularity: per pixel; Spearman ρ pooled and within image; coverage per dataset, per 8-frame
  clip and per frame. No frame-level failure prediction (AUROC / AURC) found.
- Conformal: Mondrian, localized, covariate-shift and multivalid conformal refinements tested as
  post-hoc repairs (Sec. 6, Table 2); none brings per-scene coverage to nominal [summary, 未核实].
- Key numbers [原文]: level off by a median factor 2.4; ranking holds on every backbone (pooled
  ρ 0.46); "at nominal 10 % no backbone delivers more than 3 %" coverage. UniDepth v2
  "regresses the error directly and is underconfident instead" (Sec. 5.3).
- Datasets: 13, including KITTI and Virtual KITTI 2; no DDAD, no nuScenes.
- Ground plane / extrinsics: not found.
- **Difference from us:** pixel-level calibration audit with GT; no test-time external signal,
  no frame-level failure, no geometry. Their UniDepthV2 finding (underconfident in level) is
  about the level of σ; our V0 finding is that frame-mean σ **ranks frames in the wrong
  direction** on KITTI driving drives (AUROC 0.18–0.34) — a different and stronger statement,
  but it must be reported against theirs. [推测: the two are compatible; σ can be
  underconfident per pixel and still anti-correlated with frame-level scale error, because
  frame-level error of a metric FM is dominated by global scale, which a per-pixel σ head is
  not trained to see.]
- **Risk: medium.** Must be cited for "native FM confidence is unreliable" and for
  "conformal refinements do not fix per-scene coverage". Our claim must stay frame-level and
  scale-specific.

### 2.2 Kim, Huang — MonoCal, "Calibrating the Uncertainty of Self-Supervised Monocular Depth without Labels", arXiv 2611.19188 (v1, 14 Nov 2026)
- Read: summary (HTML v1, truncated). Venue not stated. Code "will be made publicly available".
- Models: self-supervised only (MonoProb, Monodepth2, MonoViT, Lite-Mono, Poggi estimators);
  Metric3D v2 only as a labelled comparison system. No UniDepth / Depth Pro / MoGe [原文].
- Signal: learned per-pixel σ; **scale** of σ calibrated with SGM stereo residuals (Eq. 2);
  **shape** retrained on the disagreement with an independently trained network of another
  architecture (Eq. 3). No GT at test time [原文].
- Granularity: per pixel (r_med, ENCE, SI-ENCE, AUSE). No frame-level failure prediction.
- Key numbers [原文]: every evaluated uncertainty is miscalibrated in scale "by factors between
  0.6 and 6" on KITTI; MonoCal r_med 0.960 vs released MonoProb 1.937 (Table 2).
- Ground plane / conformal: not found.
- **Difference from us:** uses cross-network disagreement as a **label-free supervisory signal
  for per-pixel σ** of self-supervised (relative-scale, median-aligned family) networks; we use
  cross-model disagreement (S3) and geometry (S1) as **frame-level predictors of metric failure**
  of foundation models. Closest precedent for S3.
- **Risk: medium** for any claim that "cross-model disagreement predicts depth error" in
  general; low for the frame-level, metric-FM, failure-prediction framing.

### 2.3 Jiang et al. — DIMED, "What the Averages Hide", arXiv 2611.20518 (v1, 16 Nov 2026)
- Read: full in the 2026-12-10 scan (Section 1 there); G4 re-read Sections 5–8 via summary.
- G4-relevant content [原文 / summary]: per-image failure (metric δ1 < 0.5); 78.8 % of failures
  are pure scale failures; a cross-model comparison grades each image by how many of 11
  architectures fail (k ≥ 6 "shared"), which **needs GT** and is a retrospective analysis.
  No model confidence evaluated, no test-time predictor, no AUROC / risk–coverage, no geometric
  cue for detection, no conformal or monitoring discussion [summary, 未核实 for the
  later sections]. Conclusion advises that metric scale should not be trusted on views without
  size cues.
- **Difference from us:** DIMED documents that failures exist and are mostly scale; it does not
  predict them. It is the strongest **motivation** citation for E3 (scale failure is the
  dominant mode, so a scale-sensitive verifier such as S1 is the right target).
- **Risk: medium** only in that "shared vs model-specific failure" overlaps with our S3 idea at
  the analysis level; the authors could easily turn it into a test-time predictor in a follow-up
  [推测]. Code and per-image labels released (E2-0 reproduced Table F.2, commit 2bf185a).

### 2.4 Firouzi Daghigh, Ayat — "From Depth to Safe Depth: Uncertainty-Aware Monocular Perception for Mobile Robot Navigation", arXiv 2611.13769 (v1, 10 Nov 2026)
- Read: **full** (2026-12-12, the arXiv TeX source `main.tex`, all sections, tables and
  references; the arXiv HTML view does not exist for this paper). IEEEtran journal format, venue
  not stated. Code, models and test results announced at github.com/saeed5959/depth_safe_robot
  (not checked). Licence CC BY-NC-ND 4.0.
- Model and head [原文, Sec. III-A/B/C]: **frozen** Depth Anything V2 **metric, ViT-S, Hypersim
  (indoor) checkpoint**, 518 px input. A 0.58 M-parameter U-Net head reads the 32-channel DPT
  decoder features, log d_DA and RGB, and outputs a per-pixel log-depth correction μ and
  s = log σ. Loss: β-NLL (β = 0.5) on r = log d_GT − log d̂, pixels weighted 1/max(d_GT, 0.5 m),
  depth range [0.1, 10] m. Training: 7,045 simulated frames from 4 worlds, 5 epochs, one
  GTX 1650 (Sec. IV-D). **Needs GT depth for training.**
- Conformal part [原文, Sec. III-D]: plain **split conformal on pixels**. Score
  z = (log d̂ − log d_GT)/σ over pixels closer than 3 m of **one held-out validation world**
  (`train_03`); k = 97.7 % quantile of z, giving k = 3.0; safe depth d_DA·e^(μ − kσ). A
  constant-margin baseline d_DA·e^(−c) is calibrated to the same pixel coverage (c = 0.73,
  depth × 0.48). The guarantee is **marginal per pixel, on the calibration world**; the paper
  states it as "holds for 97.7 % of near pixels on that world". Coverage on the four test worlds
  is **not reported**; pixel exchangeability is not discussed [原文: absence in the text].
- Frame-level prediction [原文: absence]: no AUROC, no risk–coverage, no selective prediction, no
  frame rejection. The only uncertainty-quality number is AUSE 0.028 on the validation world
  (Sec. V-A). Evaluation is closed-loop navigation (success, collision, McNemar on paired
  episodes).
- Data and results [原文, Sec. IV, Tables I–IV]: **simulation only** (Gazebo Fortress, ROS 2,
  procedurally generated indoor worlds with glass, blank walls, dark regions; camera 0.55 m high,
  pitched 0.2 rad down). No real data, no driving data. Raw DA V2 AbsRel 0.262, δ1 62.5 %; with
  μ 0.134, 91.9 % (Table I); the ratio of predicted to true depth "varied between roughly 0.8 and
  2 across scenes" (Sec. V-A). Navigation over 120 paired episodes: raw 37 % success / 63 %
  collision; margin 30 % / 5 %; μ 60 % / 15 %; safe 70 % / 3 %; GT 93 % / 2 % (Table II).
- Geometry [原文, Sec. III-E]: a **floor plane from known camera height and pose is used per
  pixel**: a pixel is classified as floor if log d_est − log d_floor ≥ −τ (τ = 0.15, or max(0.15,
  kσ) for the safe variant), and its depth is replaced by d_floor. Purpose: stop the lowered
  depth bound from lifting the floor into phantom obstacles. This is a per-pixel ground
  classification for the cost map, **not** a check of whether the depth map is trustworthy, and
  it never aggregates the floor residual to a frame-level scale or failure score.
- Not used [原文: absence]: cross-model disagreement, temporal consistency, native FM confidence,
  MC dropout or ensembles as baselines (the only baselines are raw, constant margin and μ alone).
- Limitations stated [原文, Sec. VI]: simulation only, one robot, one camera, one model; flat
  floor assumed; head trained on worlds from the same generator; about 1 Hz inference. Future
  work names "navigation-aware calibration" and epistemic uncertainty for unseen environments.
- **Difference from us:** a trained per-pixel correction + σ head (needs GT, simulator-specific),
  pixel-level split conformal on one world, indoor robot navigation; we study training-free,
  frame-level failure prediction of several metric FMs on real driving data, with signals that
  need no training (S1 road plane, S3 cross-model). Their floor-plane test is the closest use of
  a ground plane as a per-pixel plausibility check that G4 has found [推测: it shows the idea of
  comparing predicted depth with the plane-implied depth is natural; our contribution cannot be
  "using the plane residual", only the frame-level verification and the evidence of when it
  works]. Their finding that DA V2 metric scale varies 0.8–2× across scenes is consistent with
  DIMED and with our b3 / V0 Depth Pro result [推测].
- **Risk: revised from medium to low-medium.** No frame-level failure prediction, no real data,
  no coverage under shift. It must still be cited (a) for "conformal calibration of a metric FM
  depth bound" (so we cannot claim the first conformal use with metric FMs), (b) for the per-pixel
  floor-plane test, and (c) as an example where a calibrated pixel margin differs sharply from a
  uniform one (40 points of navigation success, Sec. VI) — a pixel-level analogue of our
  model-conditional finding.

### 2.5 Advani, Hogale, Kumar — "Auditing Latent-Space Monitors for Autonomous Driving", arXiv 2609.30557 (v1, 24 Sep 2026)
- Read: partial (HTML). Venue not stated.
- Post-hoc frame-level failure monitors on frozen LaneSegNet (failure = mean matched Chamfer
  > 0.5 m) and VAD (ADE > 2 m, collisions, …); signals: latent density (PCA + GMM), MLP probes,
  versus output-space descriptors; AUROC, AP, selective-risk curves, source- and scene-level
  bootstrap CIs; no conformal [原文]. Claims "the first post-hoc frame-level failure monitor
  for online vectorized map generation"; finds internal access not strictly necessary.
- **Difference from us:** other task (maps / planning), learned monitors on features, no depth.
- **Risk: medium as a template**, low as a competitor. It sets the reviewer expectation for the
  E3 evaluation design: frame-level failure labels from a metric threshold, AUROC + selective
  risk, cluster bootstrap. Our V0 already follows that design (and adds LODO).

---

## 3. Pixel-level uncertainty for monocular depth (low risk)

All of these estimate **per-pixel** uncertainty and evaluate with sparsification (AUSE) or
calibration error. None predicts frame-level metric failure, none separates global scale error
from per-pixel error, none uses geometry or a ground plane, none gives conformal guarantees
[原文 for 3.1–3.5 as read; summary-level for some numbers].

- **3.1 Poggi, Aleotti, Tosi, Mattoccia, "On the uncertainty of self-supervised monocular depth
  estimation", CVPR 2020, arXiv 2005.06209.** Read: not in G4 (known; arXiv entry seen in
  search) [未核实 here]. Empirical, bootstrap, snapshot, self-teaching, log-likelihood σ for
  Monodepth2 on KITTI; AUSE. Standard baseline family. Risk: low.
- **3.2 Hornauer, El-Ghoussani, Belagiannis, "Revisiting Gradient-based Uncertainty for
  Monocular Depth Estimation", arXiv 2502.05964 (journal extension of ECCV 2022 GrUMoDepth).**
  Read: summary. Post-hoc, training-free: gradients of (d̂ − d_flip)² w.r.t. decoder features;
  Monodepth2 / MonoViT on KITTI, NYU; AUSE, nUCE. Code: github.com/jhornauer/GrUMoDepth.
  Risk: low. Note: a post-hoc, GT-free per-pixel signal that could be aggregated per frame as an
  additional baseline [推测].
- **3.3 Hornauer, Holzbock, Belagiannis, "Out-of-Distribution Detection for Monocular Depth
  Estimation", ICCV 2023, arXiv 2308.06072.** Read: abstract. Post-hoc OOD score from the
  reconstruction error of an image decoder on the depth encoder; NYU / KITTI in-distribution.
  Image-level OOD detection, but OOD ≠ metric failure. Risk: low; relevant as an **image-level
  baseline type** (input-shift detection).
- **3.4 Landgraf, Qin, Ulrich, "A Critical Synthesis of Uncertainty Quantification and Foundation
  Models in Monocular Depth Estimation", arXiv 2501.08188 (Jan 2025).** Read: summary.
  DA V2 fine-tuned for metric depth with Learned Confidence, Gaussian NLL, MC dropout,
  sub-ensembles, TTA; pixel-level (p(acc|cer), PAvPU); NYUv2, Cityscapes, HOPE, UseGeo; GNLL
  best. Requires fine-tuning. Risk: low.
- **3.5 Sudhakar, Karaman, Sze, "UfM*: Uncertainty from Motion* for DNN Depth Estimation Using
  Gaussians", arXiv 2605.23098 (May 2026).** Read: summary. Post-hoc, frozen models (incl. DA V2
  small); multi-view disagreement with given poses (static scene) via Gaussian mixture
  regression; per-pixel NLL / ECE; ScanNet, TartanAir, KITTI-360; explicitly no guarantees.
  Risk: low; closest pixel-level analogue of a **temporal / multi-view consistency** signal,
  but needs poses and evaluates calibration, not failure.
- **3.6 Qu et al., "Improving the Reliability for Confidence Estimation", ECCV 2022 [venue
  推测 from figure file names], arXiv 2210.06776.** Read: partial. Learned confidence estimator on
  a frozen depth model (SLURP setup), meta-learning for shift; KITTI → Cityscapes; AUROC and
  AUSE per pixel (SLURP AUROC 0.895 on KITTI, 0.400 on Cityscapes, Table 1). Needs GT to train
  the estimator. Risk: low; shows that **learned confidence collapses under dataset shift**,
  which supports a training-free signal for KITTI → DDAD [推测].
- **3.7 MonoProb (Marsal et al., arXiv 2311.06137)** and **Tang et al. ConfidenceNet (arXiv
  1803.05530)**: self-supervised per-pixel σ / confidence; abstract only [未核实]. Risk: low.
- **3.8 UniDepthV2 (Piccinelli et al., TPAMI 2025, arXiv 2502.20110)**: σ trained to regress
  the metric log-depth error (Sec. III-E, Eq. 5) [原文, already verified in D-A20c]. Its paper
  evaluates confidence by pixel filtering, not frame-level failure [未核实 beyond the snippet].
  This is our S2 baseline.

---

## 4. Runtime monitoring of perception (low risk)

- **4.1 Schotschneider, Pavlitska, Zöllner, "Runtime Safety Monitoring of Deep Neural Networks for
  Perception: A Survey", arXiv 2511.05982 (Nov 2025).** Read: partial. Depth-related entries in
  its Table I [原文]: Hell et al. 2021 (OOD scores from VAE / SSD for fog and rain shift on depth
  estimation, CARLA, DrivingStereo) and Klingner et al. 2022 (edge consistency between image,
  depth and segmentation, against adversarial perturbations). **No ground-plane, camera-height
  or scale plausibility check for depth** in the read text [原文 for Sec. I–V; summary for the
  rest]. This is the best available evidence that geometric verification of depth is a gap in
  the monitoring literature.
- **4.2 Antonante, Spivak, Carlone, "Monitoring and Diagnosability of Perception Systems",
  IROS 2021, arXiv 2011.07010.** Read: partial. Consistency tests between modules, over time and
  against input admissibility; combinatorial diagnosability guarantees; Apollo / LGSVL; no depth.
  Risk: low; conceptual ancestor of "consistency signals as monitors". Should be cited for the
  standards framing.
- **4.3 Liao et al., FuzzRisk, arXiv 2411.08060 (v2, Feb 2025).** Read: partial. Runtime
  collision-risk monitor from inconsistency between a 3D detector (PGD) and boxes re-derived from
  ZoeDepth metric depth (IoU, relative depth discrepancy), fuzzy inference; nuScenes; no GT at
  runtime; evaluated by correlation and recall, not AUROC; cites ISO 21448 [原文]. Risk: low;
  an example of **cross-model metric-depth inconsistency used as a runtime monitor**, at object
  level and for detection risk, not depth-failure prediction. Cite for S3 and for SOTIF framing.
- **4.4 Hell et al. 2021; Klingner et al. 2022** — only via the survey table [未核实].

---

## 5. Conformal prediction and risk control (low risk; methods we would use)

- **5.1 Angelopoulos et al., "Image-to-Image Regression with Distribution-Free Uncertainty
  Quantification", ICML 2022 (PMLR 162).** Read: search snippet [未核实 here]. Per-pixel
  intervals with risk control for any image-to-image regressor. Pixel-level, needs labelled
  calibration data from the same distribution. Risk: low.
- **5.2 Feldman, Ringel, Bates, Romano, "Achieving Risk Control in Online Learning Settings",
  arXiv 2205.09095.** Read: abstract. Online risk control; one experiment on "an online
  image-depth estimation problem" [abstract]. Relevant for a **causal / streaming** acceptance
  rule over video. Risk: low.
- **5.3 Stutts et al., "Lightweight, Uncertainty-Aware Conformalized Visual Odometry", arXiv
  2303.02207.** Read: partial. Split-conformal intervals for pose regression; marginal coverage;
  no depth. Risk: low.
- **5.4** Teneggi et al. (K-RCPS, ICML 2023); conformal 3D Gaussian splatting (arXiv 2612.15426,
  search snippet only); structured-light per-pixel conformal (arXiv 2607.11928, snippet only).
  Risk: low. [未核实]
- **5.5** 2608.29705 (Section 2.1) and 2611.13769 (Section 2.4; pixel-level split conformal on one
  simulated world, test-world coverage not reported) are the only depth / 3D works
  found that apply conformal methods; neither at frame level, neither with geometry.

Methodological note [推测]: conformal guarantees need exchangeability between calibration and
test frames. Frames within a drive are strongly dependent, and KITTI → DDAD is a covariate
shift. A credible E3 rule calibrates at the **drive level** (cluster / Mondrian conformal, or
conformal risk control with drives as units) and reports the guarantee only within a dataset,
with cross-dataset coverage measured, not claimed. 2608.29705 found that conformal refinements
did not restore per-scene coverage, which is a warning for exactly this point.

---

## 6. Ground plane / camera height (low risk for verification)

Already covered in T1 (`docs/blueprint_a_related_work.md` 2.1–2.4) and the 2026-12-10 scan
(Gamma-from-Mono, GVDepth). G4 additions:
- **Wagstaff & Kelly, "Self-Supervised Scale Recovery for Monocular Depth and Egomotion
  Estimation", arXiv 2009.03787**: per-image scale from the difference between measured and
  known camera height, used as a training loss; notes plane detection is unreliable in some
  cases [search snippet, 未核实].
- **ArticuSurDepth, arXiv 2604.02639 (Apr 2026)**: camera-height regularisation with ground-plane
  awareness, training-time only [abstract].
- **FUMET / "Camera Height Doesn't Change", ECCV 2024, arXiv 2312.04530**: camera height from car
  size priors for training [search snippet].
- **2611.13769 (Section 2.4), added 2026-12-12 after the full read:** compares each pixel's
  predicted depth with the depth of the known floor plane along its ray (log residual ≥ −τ) to
  **classify floor pixels** for a robot cost map [原文, Sec. III-E]. A per-pixel plausibility test
  against the plane, used to edit the depth map, not to judge it; no frame-level score.

In every work found, the ground plane or camera height is used to **produce or train** metric
scale; none uses it to **decide whether a given depth map can be trusted**, and none reports
frame-level failure AUROC for it (2611.13769 comes closest, with a per-pixel floor test, see
above). [推测, Section 8 limits.] The signal itself (implied camera
height vs known height) is old, so a reviewer will call S1 "obvious"; the contribution must be
the evidence of **when it works and when it does not** (V0: model-dependent).

---

## 7. Recommendation for E3 contribution points

Check against `docs/research_statement.md` (D-A19a): all points below serve sub-question 1
(reliability) or 3 (standards); point C3 serves sub-question 2 (operational boundaries).

**Claims that look defensible (no prior work found):**
- **C1. Frame-level failure prediction for metric depth FMs on driving video, from test-time
  signals, as a benchmark.** For each model × dataset × condition: AUROC, risk–coverage / AURC
  of S1 (road-plane consistency), S2 (native σ where available), S3 (cross-model disagreement),
  temporal consistency, with drive-clustered CIs and leave-one-drive-out. Prior work is
  per-pixel (Section 3) or GT-based (DIMED). Risk: medium-low. Must include pixel-level-derived
  frame baselines (mean σ, GrUMoDepth-style post-hoc, OOD score) so it is not a strawman.
- **C2. Native FM confidence does not rank frame-level metric failures** (V0: UniDepthV2 σ
  AUROC 0.18–0.34 in the declared direction on KITTI dev). Needs replication on DDAD and a
  per-pixel check (is σ fine per pixel but blind to global scale?). Cite 2608.29705, which found
  per-pixel ranking holds and UniDepthV2 underconfident; the frame-level contrast is the new
  part. Risk: medium-low; strong if it replicates, a footnote if it does not.
- **C3. Geometry is a model-conditional verifier.** The road plane detects failures when the
  model's scale error is gross and varies by frame (Depth Pro: AUROC 0.80–0.94) and does not
  when the model is well-scaled (UniDepthV2: NO_GO). Turning this into an explicit, testable
  condition (e.g. predicted usefulness of S1 from the spread of the model's oracle scale versus
  the ≈ 3 % plane noise floor) is an operational-boundary result. No prior work found. Risk:
  low-medium.
- **C4. A frame acceptance rule with explicit risk control** (conformal risk control or
  selective prediction with a guarantee, calibrated over drives): "accept frames whose signal is
  below t; the expected rate of accepted frames with AbsRel > τ is ≤ ε". Methodological novelty
  is low (standard CRC); the application, the drive-level exchangeability treatment and the
  measured cross-dataset coverage gap are new as far as found. Risk: medium-low after the full read
  of 2611.13769 on 2026-12-12 (pixel-level split conformal on one simulated world; no frame-level
  rule, no coverage under shift); originally stated as: medium (2611.13769 must be
  read in full first).

**Do not claim:**
- "first uncertainty / confidence for metric depth foundation models" (UniDepthV2, Landgraf 2025,
  2611.13769);
- "first conformal prediction for depth" (Angelopoulos 2022, 2611.13769, 2608.29705);
- "first use of the ground plane / camera height for metric scale" (T1, decades of VO work);
- "first use of model disagreement as uncertainty" (ensembles; MonoCal);
- "first frame-level failure monitor in driving" (2609.30557 for maps / planning).

**Consequences for the E3 plan (proposals, not applied):**
1. Make S3 a declared primary signal, not descriptive, given V0 and the absence of frame-level
   prior work; keep S1 primary for models of the Depth Pro type and report the model-conditional
   result (C3) as the main finding rather than a single pooled AUROC.
2. Add frame-level baselines: mean / p90 of a post-hoc per-pixel uncertainty (GrUMoDepth-style
   flip consistency, training-free) and an input-OOD score; these pre-empt the reviewer question
   "why not just aggregate existing pixel uncertainty?".
3. Plan the conformal part with drives as exchangeable units, and measure (not assume) coverage
   on DDAD after calibrating on KITTI.
4. Before E3 is written: ~~read 2611.13769 in full~~ (done 2026-12-12, Section 2.4); read 2608.29705 Sec. 5.3 and 6 in full
   (UniDepthV2 and conformal repairs); search Google Scholar / IEEE Xplore for the SOTIF-related
   depth monitoring literature (ISO 21448, ISO/PAS 8800 citations not verified here).

---

## 8. Search log (2026-12-12)

Web searches (general engine, extended mode unless noted): conformal prediction monocular depth;
failure prediction metric depth FM without GT; runtime monitoring perception depth geometric
consistency; uncertainty depth FMs Depth Anything UniDepth; ground-plane consistency plausibility
camera height; conformal risk control image-to-image depth; disagreement between depth FMs;
selective prediction risk–coverage depth; OOD detection monocular depth (standard); detect metric
scale errors with camera height road plane; learned error estimator / introspection depth;
SOTIF ISO 21448 monocular depth (standard); image-level failure detection metric depth 2026;
conformal depth pixel intervals 2025–2026; temporal / cross-model consistency depth error
without GT.

arXiv search pages: "conformal depth estimation" (33 results, 1 partly relevant: 2205.09095),
"conformal monocular depth" (5; relevant: 2611.13769), "conformal metric depth" (25; none),
"failure prediction monocular depth" (21; none), "error prediction monocular depth foundation"
(20; none), "ground plane plausibility depth" (1; none), "camera height consistency metric depth
foundation" (1; near miss 2604.02639).

Texts read (HTML, partly via summary as marked): 2608.29705, 2611.19188, 2609.30557, 2511.05982,
2011.07010, 2501.08188, 2605.23098, 2502.05964, 2210.06776, 2411.08060, 2606.16960 (SurroundNEXO:
cross-view reprojection used as a training loss and metric, not as a test-time error predictor;
multi-camera, LiDAR-prompted; risk low), 2303.02207, 2611.20518 (Sec. 5–8). Abstracts only:
2608.17553 (Scalix: per-frame scale uncertainty inside monocular SLAM, used for
optimisation, not failure detection; risk low), 2611.34393 (VEO: explains GT-defined depth
failures; cause labels near chance with humans, κ = 0.05; risk low), 2308.06072, 2205.09095,
2604.02639.

Full text read later (2026-12-12): 2611.13769, from the arXiv TeX source (no HTML view exists).

Not done / limits: no Google Scholar, IEEE Xplore, Semantic Scholar or proceedings search; no
citation-graph walk from Poggi 2020 or UniDepthV2; several 2026 arXiv papers have no venue; 2026
papers read partly through a summarising fetch tool (marked); `docs/literature/references.bib`
not updated.

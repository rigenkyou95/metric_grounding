# G5: single-model self-consistency as a failure signal for metric depth — related work

Status: **draft for user review** (2026-12-15). Scope from `docs/p1/p1a_temporal_plan.md` Section 6 (D-A26). Extends
`docs/g4_related_work.md` (its Section 7 claims stay valid unless stated here). Labels: [read] = full text or the relevant
sections read; [abstract] = abstract / metadata only; [search] = known only from a search-result snippet, to be read
before it is cited.

## 0. Summary

1. **Crop / zoom consistency of metric depth models has just been audited** (Noor and Arifin, arXiv 2611.17903,
   13 Nov 2026) [read, text extracted from the PDF]. They measure per image how depth and the predicted focal length
   change under a digital zoom (crop + resize, s ∈ [1, 3]) for released models including Depth Pro, MoGe-2-S,
   UniDepthV2-S, DA-V2 metric and Metric3Dv2, on 800 images of KITTI, NYUv2 and DIODE. They use it as a label-free
   **diagnostic and a training fix**, not as a per-frame failure predictor: the text contains no AUROC, failure prediction
   or monitoring. P1b must cite it as the source of the zoom test and can only claim the *predictive* use (does the
   per-frame zoom response predict that frame's metric failure, and does that transfer across datasets).
2. **Temporal consistency as a label-free quality signal exists for segmentation** (Varghese et al., CVPRW 2020:
   flow-warped mIoU between consecutive predictions, proposed as an online observer, strongly correlated with supervised
   mIoU) [search; the CVF PDF refused automated access] and as a **flicker metric for video depth** (Li et al., ICCVW
   2021, label-free) [search]. No work found that uses frame-to-frame consistency of *metric* depth, without flow, to
   predict frame-level metric failures. P1a's novelty claim is therefore narrow: the predictive test on metric FMs,
   and the flow-free road-pixel construction; the idea "temporal inconsistency signals unreliability" is not new.
3. **Flip consistency as depth uncertainty is old** (post-processing of Godard et al.; used as an uncertainty baseline in
   GrUMoDepth, ECCV 2022 [G4]; TTA for fine-tuned DA-V2 in the 2025 synthesis arXiv 2501.08188 [G4]). B1 is a baseline,
   as already planned.
4. **Learned heads on frozen geometric FMs predict their own errors** (FoundationCov, arXiv 2611.39478, 29 Nov 2026)
   [read]: per-pixel depth variance, pose and focal covariance for VGGT / DA3, trained with GT (Gaussian NLL), calibration
   evaluated on unseen datasets (median ANEES 0.54–2.44); no frame-level failure AUROC, up-to-scale depth only, no
   consistency signals. This is the nearest prior work to a "feature probe" (second batch) and lowers its novelty further.
5. **Frame-level failure monitors in driving** are established for planning / maps (2609.30557 [G4]; SRP, arXiv 2610.37299,
   whose "Temporal Consistency" baseline uses ego plans and controls, not perception, ROC-AUC 0.715–0.810) [read for SRP
   Section 4.1]. None for monocular metric depth found.

## 1. Sources

| Work | Status | What it does | Relevance |
|---|---|---|---|
| Noor, Arifin, "Zoom In, Scale Out", arXiv 2611.17903 (v1 13 Nov 2026) | read (PDF text) | Zoom audit: per image, log-depth ratio ≈ −α log s and focal ratio ≈ β log s, fitted through the origin, s ∈ [1, 3]; 7 main + 11 more released models; KITTI / NYUv2 / DIODE, 200 images each in the main audit (complete sets in the supplement). Pooled α: DA-V2-S 0.95, Depth Pro 0.31, MoGe-2-S 0.36, UniDepthV2-S 0.34 (KITTI 0.60), Metric3Dv2 with true K −0.07. Given the true zoomed K: MoGe-2-S −0.08, UniDepthV2-S 0.13. Fixes: FocalUnshrink (training-free), EFT+B / EFT-S (label-free fine-tuning). Per-image power-law residual median 0.061 in log depth; α grows with s | P1b crop / FoV consistency is their test; only the use as a frame-level failure predictor (AUROC, transfer, D-A26.3 gate) would be ours. Their numbers also predict that for +K inputs with the zoomed K supplied, UniDepthV2 and MoGe-2 are close to equivariant, so the +K crop signal may carry little |
| Varghese et al., CVPRW 2020, unsupervised temporal consistency metric | search (PDF HTTP 403) | Optical-flow-warped previous segmentation vs current, mIoU; label-free; correlates with supervised mIoU; suggested as an online observer | Prior art for "temporal consistency as a label-free monitor"; uses flow, segmentation, sequence-level correlation |
| Li et al., ICCVW 2021, "Enforcing Temporal Consistency in Video Depth Estimation" | search | Label-free flicker metric for video depth; used to improve stability | Prior art for a depth flicker measure; not a failure predictor |
| GrUMoDepth (Hornauer & Belagiannis, ECCV 2022) | G4 | Gradient-based post-hoc uncertainty; flip as reference; TTA variance baseline | B1 baseline lineage |
| Critical synthesis of UQ for depth FMs, arXiv 2501.08188 | G4 | DA-V2 fine-tuned metric depth with TTA (flips), MC dropout etc.; pixel-level | Flip TTA lineage |
| FoundationCov, arXiv 2611.39478 (29 Nov 2026) | read (HTML) | Heads on frozen VGGT / DA3 features predict per-pixel depth variance, pose and focal covariance; GT-supervised NLL; calibration on unseen datasets; used as weights in SLAM | Nearest to the second-batch feature probe; up-to-scale, no frame-level failure AUROC |
| Plausible Is Not Proven, arXiv 2611.34393 (25 Nov 2026) | abstract | Tests automatic failure explanations of 8 depth models (NYU, DIODE, iBims-1); most explanation labels fail independent tests; an architecture-specific failure fingerprint did not replicate across datasets | Supports the audit-paper theme (signals that look plausible do not transfer) |
| SRP, arXiv 2610.37299 | read (Section 4.1) | Driving-failure anticipation from policy representations; Temporal Consistency baseline on ego plans / controls | Frame-level monitoring in driving, not perception |
| Auditing latent-space monitors, arXiv 2609.30557 | G4 | Post-hoc frame-level monitors for map generation / planning; supervised latent probe AUROC 0.780 | Frame-level monitor prior art |
| FoundationGeo, arXiv 2607.11588; Metric3D v2, arXiv 2404.15506 | search | OOD focal lengths as the main remaining gap; canonical-camera transform | Background for why FoV / crop drives scale failure |

## 2. Consequences for P1

- **P1a (temporal):** keep the claim narrow: "a flow-free, road-pixel frame-to-frame scale-consistency signal, tested as a
  frame-level predictor of metric failure for released metric FMs on two driving datasets". Cite Varghese 2020 and
  Li 2021 for the general idea. Read the Varghese PDF before citing (needs a manual download; the CVF host refused the
  automated fetch).
- **P1b (crop / FoV):** the zoom test, its exponents and the "apparent size" explanation belong to 2611.17903. Our part
  can only be the per-frame predictive use and the transfer test. Their pooled results suggest a risk to write into the
  P1b plan before any GPU run: the zoom response is largely a *model* property (pooled α per model, narrow per-image
  residual), so its frame-to-frame variation may not track frame-level metric error. P1b should report the per-frame
  spread of α on dev before computing any AUROC.
- **Second batch (feature probe):** FoundationCov shows heads on frozen features can be calibrated across datasets for
  per-pixel uncertainty (up to scale). A metric, frame-level failure probe would still be new as far as found, but the
  novelty margin is small; keep it behind the gate (D-A26.2).
- **Audit paper (route A):** 2611.34393 (failure explanations do not survive independent tests; a fingerprint did not
  replicate across datasets) is a useful companion citation for "signals that look right on one dataset fail on another".

## 3. Not done / to do before citing

- Full text of Varghese et al. 2020 and Li et al. 2021 (host refused automated fetch / not fetched).
- Full text of 2611.34393 (PDF not decodable by the fetch tool).
- No Google Scholar / IEEE Xplore search (same gap as G4 Section 7, item 4).

## 4. Search log (2026-12-15)

Web searches (extended unless noted): test-time self-consistency failure prediction metric depth crop consistency; probe
foundation model features predict depth error (standard); TTA uncertainty monocular depth flip crop failure detection;
temporal consistency video depth reliability runtime monitoring driving; FoV / focal ambiguity metric depth crop
invariance; perception runtime monitor frame-level failure self-consistency driving; error probe frozen FM features
depth cross-dataset; "temporal consistency" monocular depth uncertainty without GT; Varghese 2020 metric (standard).
Fetched: arXiv 2611.17903 (PDF; text extracted locally with a zlib stream reader because no PDF library is installed;
equations and tables are partly garbled, numbers above checked against the extracted table rows), 2611.39478 (HTML),
2611.34393 (abstract), 2610.37299 (HTML), alphaxiv 2611.17903 (abstract). Refused: CVF PDF of Varghese 2020 (HTTP 403),
the 2611.17903 code repository (HTTP 404).

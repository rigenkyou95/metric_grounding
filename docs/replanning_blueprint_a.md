# Re-planning after Blueprint A (D-A15b)

Date: 2026-12-11. Status: **accepted; Section e answered on 2026-12-11 (D-A18).**

Trigger: D-A15b requires a re-plan before any further work item once M5's depth-accuracy claim
fails. M5 v1 was stopped at the development result (D-A16a). The metric-FM road-scale check
(D-A16b) gave WEAK.

Labels:
- **verified** = official record (clean commit, `dirty: false`);
- **preliminary** = dirty-tree run, or a reading that was not tested;
- scope: **KITTI only** unless stated. No statement below rests on a second dataset.

Terms (E2-0, E3, G1–G3, 2611.17903, "B line") are defined in `docs/glossary.md`; decisions in
`docs/decisions.md` (D-A15 to D-A17).

---

## a. Rejected claims

| Claim | What it said | Evidence against it | Documents |
|---|---|---|---|
| **C2** | A training-free, causal, probabilistic self-calibration of a frozen depth FM improves depth over single-frame calibration and HOLD. | Dev drives, 3,193 frames, verified. All 144 pre-declared M5 candidates are worse than single-frame M2 on all-pixel AbsRel: best 0.1331 vs 0.1276. M3's best smoothing is α = 1, i.e. no smoothing. With O2 (LiDAR) geometry, the per-frame limit equals M2 (0.1279), and the selected temporal constants make it 5.4 % worse. HA4c would be expected to fail; M5 v1 was not run on test (D-A16a). | `docs/blueprint_a_t9_results.md`; runs `20261210-171304_clean_selfcal_grid_dev`, `-171359_clean_selfcal_select_dev`, `-171456_clean_selfcal_oracle_sanity_dev` |
| **C3** | The filter's 1σ / 2σ intervals for log γ and pitch are calibrated (HA6: 2σ coverage in [0.85, 0.99]). | Dev, verified. No candidate reaches 0.85 for both quantities: grid maxima are 0.79 / 0.80. The selected candidate has 0.70 / 0.70. The intervals are too narrow. | same |
| **G2 as main contribution** | Training-free test-time correction of any metric FM from camera height / road plane is a top-venue contribution (the "extrinsic channel"). | Dev, verified. Primary row UniDepthV2 RGB-only: 0.0946 → 0.0940 (+0.6 %, CI of the difference contains 0, better on 1 of 5 dates); verdict WEAK under the rule fixed before the run. Large biases are removed (UniDepthV2 + K 0.1297 → 0.0979; Depth Pro 0.1636 → 0.1134), but no corrected row beats raw UniDepthV2 RGB-only. MoGe-2 gets worse (0.1596 → 0.2465). Single-frame road calibration itself is known (M2 ≈ M2-McC, T5). The user decided not to pursue G2 as the main contribution (D-A17a). | `docs/fm_road_scale_check_results.md`; run `20261210-220758_clean_fm_road_scale_eval_dev`; `docs/blueprint_a_t5_results.md`; `docs/literature/lit_scan_20261210.md` |

C1 (identifiability) is not rejected, but narrowed. What remains is the synthetic / theoretical
part and a set of negative results (b5–b7 below).

---

## b. Analytical conclusions that hold

| # | Conclusion | Strength | Scope | Source |
|---|---|---|---|---|
| b1 | The IET Table 3 geometry candidate is reproduced bitwise at L1–L3, and the legacy HOLD state machine is reproduced bitwise on 7 videos / 8,995 frames. | verified | KITTI 0005 / 0009; legacy videos | `docs/phase0_acceptance.md`, `docs/blueprint_a_t4_results.md` |
| b2 | Zero-shot metric FMs leave per-frame scale headroom on KITTI Eigen-697: H1 is 0.18 for UniDepthV2 RGB-only (borderline, depends on the oracle kind) and 0.33–0.70 for the others. Even with the per-frame oracle scale, AbsRel stays at 0.072–0.076, so most of the error is not a global scale. | verified | KITTI (Eigen-697) | `docs/e1_4_results.md` |
| b3 | With true intrinsics, UniDepthV2, Depth Pro and MoGe-2 are 8–14 % too shallow under our protocol. Part of this is padding / view-dependent; the cause is only partly explained. This conflicts with arXiv 2611.20518 (G1). | verified (numbers); cause preliminary | KITTI | `docs/e1_4_results.md`, `docs/e1_crop_ablation.md`, lit scan §1 |
| b4 | The error of the fixed-extrinsics geometry candidate comes mainly from per-date extrinsics: the date oracle reduces road AbsRel by 28 %, and the gain transfers across drives of the same date. | verified | KITTI, 3 dates checked | `docs/e1_5_6_results.md` |
| b5 | A disparity shift exists (LiDAR-fitted affine beats scale by 32 % on road pixels) but cannot be estimated from road anchors. Anchor-fitted affine is 11 % worse. It remains not useful when pitch comes from flow (E-A3). | verified | KITTI | `docs/e1_5_6_results.md`, `docs/blueprint_a_t8_results.md` |
| b6 | Observability: a single road frame confounds pitch with shift (P1) and scale with height (P2), and flow plus road is identifiable given H (P5). Under correlated noise the shift's CRB std (0.30) exceeds its typical size, so the kill criterion triggered (D-A10). | verified (numerics, synthetic + 0005 residuals) | analysis; KITTI noise model | `docs/blueprint_a_observability.md` |
| b7 | Single-frame depth-plane calibration of DA V2 (M2) closes 84 % of the M0 → date-oracle gap on road pixels (HA1a holds, CI upper end above the threshold), and it equals the McCraith-style baseline. HA1b fails by the declared rule. | verified | KITTI (Eigen-697) | `docs/blueprint_a_t5_results.md` |
| b8 | Flow-plane pitch (M4) has a median error of 0.313° on test (HA2 fails; 09_29 date bias +0.69°). The error drops with speed. Pitch barely changes the single-frame scale. | verified | KITTI test drives | `docs/blueprint_a_t8_results.md` |
| b9 | For DA V2 relative depth, better camera geometry does not improve depth accuracy: the O2 per-frame limit equals M2. The remaining gap to the per-frame oracle (0.1276 vs 0.1131) is a road-pixel-scale vs whole-image-scale mismatch. | verified (numbers, dev); reading preliminary | KITTI dev drives | `docs/blueprint_a_t9_results.md` |
| b10 | Temporal smoothing of the road-plane scale hurts depth even with oracle geometry. The filter's uncertainty is over-confident. The likely reason is that road-term errors are correlated between frames. | verified (numbers, dev); reason preliminary | KITTI dev drives | same |
| b11 | M5 improves pitch / roll over M2 on dev: median error 0.16° vs 0.28° (pitch) and 0.45° vs 0.66° (roll). | verified (dev only; never run on test) | KITTI dev drives | same |
| b12 | The road-plane scale from a metric FM's own depth removes large scale biases but not the error of an already well-scaled model. For UniDepthV2 RGB-only, the road-scale error (robust std 0.031 in log) is as large as the spread of the oracle scale (0.033). The "≈ 3 % road-scale noise floor" and "near-range only" readings are untested. | verified (numbers); reading preliminary | KITTI dev drives, 4 FMs | `docs/fm_road_scale_check_results.md` |

---

## c. Missing evidence

1. **E2-0 reproduction.** Reproduce the KITTI bias numbers of arXiv 2611.20518 (Table F.2) with its
   protocol: MoGe official evaluation code, 652 annotated-GT frames, a 2:1 view with the
   principal point centred. Until this matches, our FM inference pipeline and b3 are not
   validated against an external reference. Hard prerequisite for everything below.
2. **2611.17903 check.** Does it cover the wider-FoV direction (zoom-out, s > 1)? Does it use
   driving data? Does it test real wide-FoV full-frame input? Status: not checked.
3. **3 % road-scale noise.** b12's floor reading is untested. A test would decompose the
   road-scale error by distance band, mask boundary and road slope with LiDAR (dev drives only),
   and compare road-band scale with whole-image scale per depth band.
4. **Second dataset.** No result exists outside KITTI. E3 plans DDAD, nuScenes and Argoverse 2.
   None is downloaded or has a data layer, GT projection or protocol here.

---

## d. Decided directions

- The short-paper "B line" (IV/ITSC paper on M5 pitch / roll) is set aside (D-A17b).
- G2 is not the main contribution (D-A17a).
- Blueprint A code is frozen in place and tagged `blueprint-a-final` (D-A17c, D-A17d).
- Next stage, in order:
  1. **E2-0**: reproduction of 2611.20518 on KITTI.
  2. **E2-1 to E2-3**: input modes (full frame / centre crop / multi-view virtual cameras), the
     headroom analysis redone on the best input mode, and road-scale correction on that mode.
  3. **E3**: multi-dataset failure map of metric FMs (KITTI, DDAD, nuScenes, Argoverse 2; several
     models and input modes; stratified statistics; oracle ladder raw → per-frame scale →
     per-frame affine → per-depth-band scale → per-region scale → residual). Candidate problems
     for CVPR 2028 are screened by five criteria: large, general, not a protocol artefact,
     unsolved, and with a feasible signal. Decision in mid-February.

---

## e. Decisions for the user

Each item has a recommended option marked (rec.).

1. **M5 v1 on the test drives.**
   - (A, rec.) Only inside a later joint pre-registration, as an ablation row (D-A16a as is).
   - (B) Run once now with a frozen v1, as a formal negative result.
   - (C) Never; report it as a development result only.
2. **Annotated KITTI GT for E2-0** (the KITTI depth-completion annotated maps; the exact
   download size has not been checked yet).
   - (A, rec.) Download now, after a size check is reported to you.
   - (B) First try to obtain the 652-frame list and the evaluation code, and download only what
     they need.
3. **First additional dataset for E3.**
   - (A, rec.) DDAD: used by 2611.20518 and by GVDepth, so it is directly comparable.
   - (B) nuScenes.
   - (C) Argoverse 2.
   - (D) All three before the February decision. Storage and download time are large and not
     yet estimated.
4. **Models in E2 / E3.**
   - (A, rec.) The four E1 models (UniDepthV2, MoGe-2, Depth Pro, DA-V2 Metric) plus the models
     2611.20518 evaluates.
   - (B) The E1 models only.
   - (C) Add newer models after a literature update.
5. **The 3 % road-scale-noise test (c3).**
   - (A) Now, on dev drives, as a short descriptive analysis (about half a day).
   - (B, rec.) Inside E2-3, on the best input mode.
   - (C) Drop it.
6. **Large caches (step 7 of the wrap-up).**
   - (A, rec.) Archive the flow and sequence-input caches to the external disk once it is ready,
     and keep the official-record manifests and per-frame CSVs on E:.
   - (B) Keep everything on E: until E3 starts.
7. **Tag position.** `blueprint-a-final` currently points to 8ee2917, but the wrap-up adds commits
   (exact-check v2, environment lock, CLAUDE.md freeze, this document).
   - (A, rec.) Move the tag to the final wrap-up commit. The remote tag must then be force-updated
     by you in cmd.
   - (B) Keep the tag at 8ee2917 and add `blueprint-a-wrapup` on the final commit.

**Answers (user, 2026-12-11; D-A18 in `docs/decisions.md`):** 1A, 2A, 3A, 4A, 5B, 6B, 7B.
For item 6, no external disk is available before the new budget (expected April 2027), so all
caches stay on E: and E2 / E3 storage is planned within E:.

# E1-4b: centre-crop ablation of the shallow-depth bias (design, written before any run)

Date: 2026-12-05. Requested by the user after E1-4 (`docs/e1_4_results.md`).

## Question

With the true focal length, UniDepthV2, Depth Pro and MoGe-2 predict depth that is 8–14 %
too shallow on the Eigen test split (median per-frame oracle scale 1.08–1.14). Hypothesis
**HA**: KITTI's extreme aspect ratio (W/H ≈ 3.3) contributes to this bias, because the
models handle it unusually:
- Depth Pro resizes any input to 1536×1536 (anisotropic: KITTI rows stretched 3.3× more than columns);
- UniDepthV2 pads the image top and bottom to the aspect bound 2.5;
- MoGe-2 keeps the aspect ratio (token grid adapted).

## Design (fixed before results)

- Input variants: the full image (aspect ≈ 3.3, existing E1-4 runs), and **centre crops of
  full height** with aspect 2.0 (W' = round(2.0·H), inside UniDepth's bounds, no padding)
  and 4/3 (W' = round(4/3·H)). Columns `x0 = (W − W') // 2`; rows unchanged.
  Intrinsics for a crop: fx, fy and cy unchanged, `cx' = cx − x0` (UniDepth K; MoGe's fov_x uses W';
  Depth Pro's f_px is unchanged). The model sees only the crop; the depth is written back into a
  full-size map (NaN outside the crop).
- Models and modes: UniDepthV2, Depth Pro, MoGe-2, each with KITTI intrinsics and RGB-only;
  DA-V2 Metric (RGB-only) as a reference without a focal input. 14 new runs, 697 frames each.
- Evaluation: the existing headroom script with the GT restricted to the **4/3 strip**
  (the narrowest crop), so every variant is scored on identical pixels. Primary protocol
  `standard_eigen`, monodepth2 GT, primary oracle `median_ratio`.
- Reported per model, mode and aspect: raw AbsRel, median per-frame oracle scale `s`, and
  (RGB-only) the median estimated focal length.

## Expected outcomes (declared in advance)

- **HA supported** for a model if, with KITTI intrinsics, `|s − 1|` falls monotonically
  from full → 2.0 → 4/3 and the 4/3 value is at most half of the full-image value on the same strip.
- **HA not supported** if `s` with intrinsics changes by less than 0.02 between full and 4/3.
- Anything in between is reported as inconclusive.

## Known confounds

- A crop also narrows the horizontal field of view and removes context at the sides. With
  intrinsics given, the focal length is fixed, but the scene content still changes.
  RGB-only focal estimates may change for this reason alone.
- The full-image predictions scored on the strip are not the E1-4 numbers (which used the
  full Garg crop); they are recomputed here on the strip.
- Eigen test split frames are used. This is an analysis of a known bias, not a model selection,
  and no parameter is tuned on these results.

---

## Results (2026-12-05, preliminary: dirty tree, scripts not yet committed)

Runs: record `outputs/e1crop_runs_20261205-091457.txt` (14 inference runs, 697/697 frames
each). Evaluation `outputs/20261205-095145_e1crop_headroom_strip43` (4/3 strip, all 21
variants) and `outputs/20261205-095524_e1crop_headroom_strip2` (2.0 strip, full + 2.0).
GT bitwise identical to `gt_depths.npz` for 697 frames; no frame dropped. The crop was checked
on one output: columns 371–870 finite, NaN elsewhere, `crop_x0` = 371.

### On the 4/3 strip (identical pixels for all 21 variants; s = median per-frame oracle scale)

| Model, mode | full: AbsRel / s | 2.0: AbsRel / s | 4/3: AbsRel / s |
|---|---|---|---|
| UniDepthV2, KITTI K | 0.1009 / 1.082 | 0.0621 / 1.011 | 0.0604 / 1.011 |
| Depth Pro, KITTI f | 0.1284 / 1.078 | 0.1161 / 1.052 | 0.1321 / 1.086 |
| MoGe-2, KITTI fov | 0.1355 / 1.143 | 0.1179 / 1.035 | 0.1419 / 1.021 |
| UniDepthV2, RGB-only | 0.0780 / 0.989 | 0.0825 / 1.006 | 0.1117 / 0.950 |
| Depth Pro, RGB-only | 0.1307 / 0.949 | 0.2255 / 1.266 | 0.2868 / 1.382 |
| MoGe-2, RGB-only | 0.2234 / 1.277 | 0.2843 / 1.388 | 0.3262 / 1.481 |
| DA-V2 Metric | 0.1143 / 1.016 | 0.1001 / 1.016 | 0.0951 / 1.020 |

AbsRel after the per-frame oracle (same strip), with K: UniDepth 0.065 / 0.053 / 0.050;
Depth Pro 0.056 / 0.055 / 0.059; MoGe **0.057 / 0.106 / 0.129**.
Median focal estimated by the RGB-only models (true ≈ 721.5 px): UniDepth 833 / 713 / 773;
Depth Pro 803 / 605 / 567; MoGe 617 / 511 / 477.

### Pre-declared criteria (with K; |s − 1| at full / 2.0 / 4/3)

| Model | full | 2.0 | 4/3 | Verdict by the declared rule |
|---|---|---|---|---|
| UniDepthV2 | 0.0821 | 0.0106 | 0.0110 | **inconclusive**: 4/3 ≤ half of full, but not strictly monotone (2.0 → 4/3 rises by 0.0004) |
| Depth Pro | 0.0776 | 0.0518 | 0.0860 | **not supported** (full vs 4/3 differ by 0.008 < 0.02) |
| MoGe-2 | 0.1427 | 0.0347 | 0.0214 | **supported** by the rule, but see the depth distortion below |

### Exploratory check (not a result: no manifest, 100 frames of 4 drives of 2011_09_26)

Median oracle scale per GT-depth bin on the 4/3 strip (1–10 / 10–20 / 20–40 / 40–80 m):
- MoGe K full 1.10 / 1.14 / 1.18 / 1.22; MoGe K 4/3 **0.81 / 1.01 / 1.16 / 1.27**;
- UniDepth K full 1.12 / 1.07 / 1.03 / 1.04; UniDepth K 4/3 1.02 / 1.00 / 0.99 / 1.01.

### Reading (inferred, to be confirmed)

- UniDepthV2: on a 2:1 or 4:3 crop with the true K, the bias essentially disappears at all
  depths and AbsRel drops from 0.101 to 0.060 on the same pixels. The full KITTI image is the
  only variant that UniDepth pads (to 2.5, with 0 in normalised space, i.e. the ImageNet mean
  colour; `unidepthv2.py` L294). Whether the padding or the aspect ratio
  itself is responsible is not separated; a 2.5 crop (no padding) would separate them.
- Depth Pro: the bias stays at 5–9 % for squash factors 3.3, 2.0 and 1.33, so the square
  resize is not its cause.
- MoGe-2: the median scale approaches 1 on crops, but the error becomes depth-dependent
  (near too deep, far too shallow) and the oracle-frame AbsRel doubles. Consistent with
  MoGe's design: a given focal fixes only a z-shift of the affine-invariant point map, so a
  large gap between the given focal (721 px) and the one implied by the point map (≈ 477 px
  on the 4/3 crop) is absorbed by the shift, which bends relative depth. The declared
  criterion (median s only) does not capture this.
- RGB-only focal estimates change strongly with the crop (declared confound), and Depth Pro's
  RGB-only depth follows them exactly.

---

## E1-4c: 2.5 crop for UniDepthV2 (design, written 2026-12-07 before the run)

Question: is UniDepthV2's bias with K on the full image caused by its **zero padding**
(full KITTI images are padded top and bottom to aspect 2.5) or by the **wide aspect ratio**?

- Verified with the upstream `get_paddings` (bounds [0.5, 2.5]) for all 5 KITTI image sizes:
  the full image is padded by 59–61 rows top and bottom; the 2.5 centre crop (W' = round(2.5·H),
  925–940 px) gets **zero** padding.
- Runs: UniDepthV2 with KITTI K and RGB-only, `--crop-aspect 2.5`, 697 frames. Scored on
  the same 4/3 strip together with the existing full, 2.0 and 4/3 variants.
- Decision rule (with K, |s − 1| on the 4/3 strip; full = 0.082, 2.0 = 0.011):
  - **padding explanation supported** if |s − 1| at 2.5 ≤ 0.02;
  - **aspect explanation supported** if |s − 1| at 2.5 ≥ 0.05;
  - inconclusive otherwise.
- Remaining confound: the 2.5 crop still drops about 25 % of the image width at the sides.

### E1-4c results (2026-12-07, preliminary: dirty tree)

Runs: `outputs/20261207-192906_e1crop_unidepth_v2_vitl_kitti_a25`,
`-193042_e1crop_unidepth_v2_vitl_none_a25` (697/697 frames, no GT access, crop widths
925–940 px). Evaluation on the 4/3 strip: `outputs/20261207-193159_e1crop25_headroom_strip43`
(8 UniDepth variants; 697 frames, none dropped). AbsRel differs from the 21-variant table in
the 4th decimal because the common-pixel intersection now excludes fewer pixels (no MoGe
failures).

| UniDepthV2 | full (padded) | 2.5 (no pad) | 2.0 | 4/3 |
|---|---|---|---|---|
| K: AbsRel / s | 0.1010 / 1.082 | **0.0650 / 1.009** | 0.0622 / 1.011 | 0.0605 / 1.011 |
| K: AbsRel after frame oracle | 0.0650 | 0.0572 | 0.0534 | 0.0498 |
| RGB-only: AbsRel / s | 0.0781 / 0.989 | 0.0887 / 0.978 | 0.0826 / 1.006 | 0.1118 / 0.950 |
| RGB-only: median f_est (px) | 833 | 732 | 713 | 773 |

**Verdict by the declared rule: padding explanation supported** (|s − 1| = 0.0092 ≤ 0.02 at 2.5).
Going from the full image to the 2.5 crop removes the padding and only 25 % of the width;
the bias drops from 8.2 % to 0.9 %, as much as for the 2.0 and 4/3 crops.
Caveat: the crop also removes side context, so content is not perfectly controlled. A test
that controls it would add the same padding to the 2.5 crop itself; not done.

---

## E1-4d: padding control with the content fixed (design, written 2026-12-08 before the run)

Question: E1-4c removed the padding *and* 25 % of the side content at once. Does adding the
padding back to the 2.5 crop bring the bias back?

- Input: the 2.5 centre crop with mean-colour rows added above and below, exactly as many
  as UniDepth pads the full image (59–61 + 59–61 rows; `--pad-rows-like-full`). The padded
  input has aspect ≈ 1.9, so UniDepth adds no padding of its own; `cy` is shifted by the top rows.
- Validation of the padding (2 frames of 0005, not in the Eigen split): padding the full image
  ourselves reproduces UniDepth's internal padding, median relative depth difference 0–5e-4,
  max ≤ 2.7e-2 (fp16), while repeated runs of the same input are bitwise identical.
  Unit test `test_unidepth_external_padding_matches_internal`.
- Remaining difference from the full-image case: the padded crop (938×496) is not downscaled,
  the padded full image (1242×496) is downscaled by ≈ 1.3 % to the pixel budget.
- Runs: UniDepthV2 with K and RGB-only, 697 frames; scored on the 4/3 strip with the existing
  full and 2.5 variants.
- Decision rule (with K, |s − 1|; full = 0.082, 2.5 without padding = 0.009):
  - **padding causal (content-controlled)** if |s − 1| of the padded 2.5 crop ≥ 0.05;
  - **padding not causal** (the side content explains E1-4c) if ≤ 0.02;
  - inconclusive otherwise.

### E1-4d results (2026-12-08, preliminary: dirty tree)

Runs: `outputs/20261208-082848_e1crop_unidepth_v2_vitl_kitti_a25pad`,
`-083024_e1crop_unidepth_v2_vitl_none_a25pad` (697/697 frames, no GT access; pad rows per
frame (59, 60), (60, 60) or (60, 61)). Evaluation on the 4/3 strip:
`outputs/20261208-083154_e1crop25pad_headroom_strip43` (697 frames, none dropped).

| UniDepthV2 | full (internal padding) | 2.5 crop, no padding | 2.5 crop + same padding |
|---|---|---|---|
| K: AbsRel / s | 0.1010 / 1.082 | 0.0650 / 1.009 | **0.0753 / 1.038** |
| K: AbsRel after frame oracle | 0.0650 | 0.0572 | 0.0616 |
| RGB-only: AbsRel / s | 0.0781 / 0.989 | 0.0887 / 0.978 | 0.0774 / 0.993 |
| RGB-only: median f_est (px) | 833 | 732 | 771 |

**Verdict by the declared rule: inconclusive** (|s − 1| = 0.038, between 0.02 and 0.05).
Arithmetic on the table: adding the padding back restores (0.0384 − 0.0092) / (0.0821 − 0.0092)
= 40 % of the bias gap between the full image and the unpadded crop. The RGB-only focal estimate
moves by a similar share, (771 − 732) / (833 − 732) = 39 %.
Reading (inferred): the padding is a real but partial cause. The rest of the full-image bias
goes with the side content (≈ 25 % of the width) or the ≈ 1.3 % downscale, which this design
does not separate.

---

## Official clean record (2026-12-08, commit e38bf6e)

All E1-4b/c/d runs were repeated on the clean commit e38bf6e (record
`outputs/clean_runs_e38bf6e.txt`, manifests dirty = false). Every prediction is bitwise
identical to the preliminary run (697/697 frames for each of the 25 inference runs), and every
value in the summary tables is identical (max abs diff 0). Clean evaluations:
`outputs/20261208-095641_clean_e1crop_headroom_strip43` (4/3 strip, 21 variants),
`outputs/20261208-100022_clean_e1crop_headroom_strip2` (2.0 strip),
`outputs/20261208-100320_clean_e1crop25pad_headroom_strip43` (UniDepth full / 2.5 / 2.5 + padding / 2.0 / 4/3).
The results above therefore stand as verified; the "preliminary" labels refer to the first runs.

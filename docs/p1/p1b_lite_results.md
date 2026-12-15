# P1b-lite: zoom response alpha and the B1 split (development subsets, descriptive)

Status: **verified result** (2026-12-15). Plan `docs/p1/p1bc_plan.md` Section 2, D-A27. Development data only.

Runs (all completed; T0 passed on every frame and variant):
- subset `outputs/20261215-231613_p1b_subset_prelim` (commit 34bdb47): DDAD dev 75 scenes x 8 = 600 frames,
  KITTI dev 7 drives x 40 = 280 frames, seed 20261208;
- KITTI zoom / flip inference `outputs/20261215-231642_p1b_zoom_kitti_dev` (clean 34bdb47);
- DDAD zoom / flip inference `outputs/20261215-232236_p1b_zoom_ddad_dev` (clean 4d0b048; the only change from
  34bdb47 is that completed preliminary stored depth runs are accepted, see the dev log);
- analysis `outputs/20261215-233840_p1b_analysis` (clean 4d0b048).
T0: depth byte-identical to the stored runs (DDAD float16 E3 npz, KITTI float32 npy) and B1 equal to the stored
`flip_absdlog_median`, 1,760 / 1,760 frame-variant pairs. GT guard: no blocked open attempt.

## 1. Kill rule (plan 2.3 item 3): **crop route killed**

UniDepthV2 RGB, rho(alpha, |log s*|): DDAD **−0.736** [−0.797, −0.660], KITTI **+0.200** [−0.130, +0.450].
KITTI is below 0.3 in absolute value and the signs differ, so the declared rule stops the crop route; full-dev alpha
is not computed and alpha does not enter the D-A26.3 gate.

## 2. Alpha (D proportional to s_eff^−alpha; 0 = equivariant)

| Dataset | Variant | median | IQR | 5–95 % | between-scene share | median m_1.5 / m_2.0 |
|---|---|---|---|---|---|---|
| DDAD | RGB | 0.571 | 0.170 | 0.348–0.691 | 0.65 | −0.248 / −0.389 |
| DDAD | +K | 0.175 | 0.041 | 0.118–0.223 | 0.41 | −0.087 / −0.112 |
| KITTI | RGB | 0.516 | 0.152 | 0.134–0.614 | 0.48 | −0.222 / −0.351 |
| KITTI | +K | 0.142 | 0.081 | 0.061–0.230 | 0.43 | −0.057 / −0.100 |

Spearman with scene-bootstrap 95 % CI:

| Dataset | Variant | rho(alpha, log s*) | rho(alpha, \|log s*\|) | rho(\|alpha\|, \|log s*\|) |
|---|---|---|---|---|
| DDAD | RGB | −0.729 [−0.796, −0.644] | −0.736 [−0.797, −0.660] | −0.736 [−0.797, −0.660] |
| DDAD | +K | −0.101 [−0.225, +0.026] | −0.101 [−0.218, +0.022] | −0.101 [−0.218, +0.022] |
| KITTI | RGB | −0.394 [−0.628, −0.109] | +0.200 [−0.130, +0.450] | +0.200 [−0.127, +0.451] |
| KITTI | +K | −0.245 [−0.606, +0.128] | −0.245 [−0.606, +0.128] | −0.246 [−0.607, +0.128] |

Context for the signed vs absolute rows (descriptive): the share of subset frames with s* > 1 is 95 % (DDAD RGB),
83 % (DDAD +K), 34 % (KITTI RGB) and 100 % (KITTI +K); median log s* 0.078, 0.018, −0.012, 0.080.

## 3. B1 split (s = 1, same subsets)

q80 AUROC [scene-bootstrap CI] / within-scene AUROC; Spearman with |log s*| and with abs_rel_oracle_s.

| Dataset | Variant | Signal | pos / n | AUROC | within | rho \|log s*\| | rho oracle AbsRel |
|---|---|---|---|---|---|---|---|
| DDAD | RGB | B1 | 128 / 600 | 0.604 [0.525, 0.684] | 0.598 | +0.288 | +0.177 |
| DDAD | RGB | B1_scale | | 0.602 [0.517, 0.686] | 0.624 | +0.257 | +0.087 |
| DDAD | RGB | B1_struct | | 0.569 [0.504, 0.630] | 0.470 | +0.129 | +0.294 |
| DDAD | +K | B1 | 120 / 600 | 0.654 [0.583, 0.722] | 0.526 | +0.020 | +0.230 |
| DDAD | +K | B1_scale | | 0.458 [0.370, 0.542] | 0.404 | +0.039 | −0.060 |
| DDAD | +K | B1_struct | | 0.704 [0.632, 0.771] | 0.582 | −0.040 | +0.306 |
| KITTI | RGB | B1 | 28 / 280 | 0.674 [0.581, 0.859] | 0.538 | +0.206 | +0.249 |
| KITTI | RGB | B1_scale | | 0.634 [0.540, 0.854] | 0.532 | +0.128 | +0.117 |
| KITTI | RGB | B1_struct | | 0.628 [0.569, 0.720] | 0.540 | +0.181 | +0.294 |
| KITTI | +K | B1 | 19 / 280 | 0.638 [0.368, 0.754] | 0.548 | −0.074 | +0.275 |
| KITTI | +K | B1_scale | | 0.620 [0.309, 0.731] | 0.610 | −0.188 | +0.185 |
| KITTI | +K | B1_struct | | 0.662 [0.489, 0.798] | 0.551 | +0.105 | +0.320 |

(Spearman CIs are in `b1_stats.csv`.) Subset AUROCs are descriptive; no gate is applied on the subset.

KITTI subset caveat: the draw is equal-weight per drive (40 frames each), while the q80 positives of KITTI dev sit
almost only in drives 0020 and 0042 (full dev 626 / 639 for RGB, 623 / 639 for +K). The subset therefore has few
positives (RGB 28 = 9 in 0020 + 16 in 0042 + 3 elsewhere; +K 19 = 7 + 9 + 3 in 0011, i.e. 10 % and 7 % against 20 %
in full dev), concentrated in those two drives; the subset AUROCs are not comparable with full-dev AUROCs.

## 4. Reading [hypothesis]

- UniDepthV2 is far from zoom-equivariant without intrinsics (alpha about 0.5–0.6: a 2x zoom lowers depth by about
  30 %), and much closer with the correct zoomed K (alpha about 0.15).
- On DDAD RGB, frames whose depth responds more strongly to zoom have a smaller oracle scale correction
  (rho −0.73). On KITTI RGB the signed relation has the same direction (−0.39), but s* straddles 1 there (34 % of
  frames above 1), so the declared |log s*| statistic is weak (+0.20) and the rule kills the route. The signed
  agreement is reported as an observation only; it does not reopen the route under D-A27.
- B1_struct carries most of the oracle-AbsRel association (rho about 0.29–0.32 in all four rows), B1_scale is the part
  that tracks |log s*| on RGB. With +K on DDAD, B1_struct (0.704) is the better q80 ranker and B1_scale is
  uninformative (0.458). This is input for P1c's scale / structure probe heads.
- Side note: `pred_fx` in the run CSVs is UniDepthV2's own camera-head output; it is the same with and without K
  (the +K forward pass reports the predicted, not the given, intrinsics).

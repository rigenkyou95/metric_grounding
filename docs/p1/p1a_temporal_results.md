# P1a results: temporal self-consistency on DDAD dev and KITTI dev (D-A26)

Status: **verified result** (development splits only; no test data read). 2026-12-15.
Plan: `docs/p1/p1a_temporal_plan.md` (confirmed before any signal was computed). Gate: D-A26.3, reading B
(user choice 2026-12-15, same target variant on both datasets, CI lower bound on DDAD dev only).

## 0. Runs (all at clean commit d2fbaa3)

| Stage | Run directory |
|---|---|
| DDAD dev signals (75 scenes, 6,350 frames × 7 variants) | `outputs/20261215-211611_p1a_temporal_signals_ddad` |
| KITTI dev signals (7 drives, 3,193 frames × 7 variants) | `outputs/20261215-212229_p1a_temporal_signals_kitti` |
| Analysis (AUROC, CI, within-scene AUROC, gate, T0) | `outputs/20261215-213033_p1a_temporal_analysis` |

T0 passed: the baseline `b1_flip_median` q80 AUROC on all frames equals the R1 (DDAD) and R2 dev (KITTI) monitor
values for all 14 rows (|diff| = 0).

## 1. Gate verdict: **FAILED** (reading B; also failed under reading A)

| Condition | T1 | T2 | T3 |
|---|---|---|---|
| (1) rows with q80 AUROC ≥ 0.70 (need ≥ 4 of 7), DDAD / KITTI | 0 / 0 | 0 / 0 | 1 / 1 |
| (2) stable rows < 0.5 (need none) | DDAD: UniDepthV2+K, DA-V2; KITTI: UniDepthV2+K | none | DDAD: UniDepthV2+K, DA-V2; KITTI: UniDepthV2+K |
| (3) UniDepthV2 RGB or +K: ≥ baseline + 0.05 and ≥ 0.70 (DDAD CI lo > 0.60) | no | no | no |

Condition 3, common frames (signal / baseline `b1_flip_median`, DDAD CI lower bound in brackets):

| Signal | DDAD RGB | DDAD +K | KITTI RGB | KITTI +K |
|---|---|---|---|---|
| T1 | 0.572 / 0.631 (0.530) | 0.492 / 0.663 (0.451) | 0.524 / 0.579 | 0.493 / 0.544 |
| T2 | 0.570 / 0.631 (0.525) | 0.504 / 0.663 (0.470) | 0.535 / 0.579 | 0.503 / 0.544 |
| T3 | 0.643 / 0.631 (0.561) | 0.478 / 0.663 (0.397) | 0.526 / 0.579 | 0.495 / 0.544 |

No primary signal beats the baseline on a UniDepthV2 row by 0.05 on either dataset; only T3 on DDAD RGB is above the
baseline at all (+0.012).

## 2. Monitor table (q80, each signal on its own defined frames; AUROC)

Variant order: UniDepthV2+K, UniDepthV2 RGB, Depth Pro+f, Depth Pro, MoGe-2+fov, MoGe-2, DA-V2 Metric.
Rows marked * are descriptive (not part of the gate). All rows are stable (positives 19.95–20.26 %).

Frames used per signal (same for all 7 variants; no value is imputed). DDAD dev (6,350 frames): T1, T1-scaled, T1-full,
T1-fixed-roi 6,275 (75 dropped = frame t = 0 of each scene), T2 6,200 (150), T3 6,125 (225), baseline 6,350. KITTI dev
(3,193 frames): T1 and T1-scaled 3,184 (9 dropped: 7 frames t = 0 and 2 frames with fewer than 500 common road pixels),
T1-full and T1-fixed-roi 3,186 (7), T2 3,176 (17), T3 3,172 (21), baseline 3,193.

DDAD dev:

| Signal | U+K | U | DP+f | DP | M+fov | M | DA-V2 |
|---|---|---|---|---|---|---|---|
| T1 | 0.491 | 0.572 | 0.640 | 0.528 | 0.530 | 0.556 | 0.480 |
| T2 | 0.503 | 0.570 | 0.628 | 0.509 | 0.514 | 0.550 | 0.517 |
| T3 | 0.478 | 0.643 | **0.737** | 0.572 | 0.538 | 0.630 | 0.496 |
| T1-scaled* | 0.440 | 0.493 | 0.594 | 0.579 | 0.516 | 0.536 | 0.451 |
| T1-full* | 0.504 | 0.581 | 0.652 | 0.531 | 0.526 | 0.562 | 0.492 |
| T1-fixed-roi* | 0.499 | 0.573 | 0.639 | 0.527 | 0.539 | 0.558 | 0.494 |
| b1_flip_median (baseline) | 0.663 | 0.629 | 0.669 | 0.539 | 0.494 | 0.587 | 0.725 |

KITTI dev:

| Signal | U+K | U | DP+f | DP | M+fov | M | DA-V2 |
|---|---|---|---|---|---|---|---|
| T1 | 0.493 | 0.525 | 0.652 | 0.619 | 0.549 | 0.544 | 0.553 |
| T2 | 0.503 | 0.535 | 0.652 | 0.614 | 0.537 | 0.544 | 0.583 |
| T3 | 0.495 | 0.525 | **0.751** | 0.689 | 0.596 | 0.600 | 0.594 |
| T1-scaled* | 0.487 | 0.515 | 0.513 | 0.535 | 0.536 | 0.539 | 0.557 |
| T1-full* | 0.503 | 0.517 | 0.657 | 0.617 | 0.569 | 0.547 | 0.553 |
| T1-fixed-roi* | 0.502 | 0.520 | 0.652 | 0.617 | 0.555 | 0.542 | 0.551 |
| b1_flip_median (baseline) | 0.545 | 0.581 | 0.689 | 0.647 | 0.615 | 0.657 | 0.795 |

T3 on Depth Pro+f, CI and within-scene AUROC (rounded to 3 decimals): DDAD 0.737 [0.673, 0.797], within-scene 0.668;
KITTI 0.751 [0.460, 0.822], within-scene 0.727 (KITTI has 7 drives, CI for reference only).

`monitor.csv` also holds the common-frame rows and the descriptive abs015 rows. abs015, primary signals: the only stable
row ≥ 0.70 is Depth Pro+f T3 on KITTI (0.729); the DDAD 0.767 (MoGe-2 T3) is an unstable row (98 % positives) and is not
read; UniDepthV2+K on DDAD is unstable (1.4 % positives).

## 3. Reading against the expectations written before the run (plan Section 4.2)

- **As expected [verified]:** the gate is not passed. UniDepthV2+K, the noise-floor reference of the plan (smallest
  within-scene scale variation, Section 4.1), is at chance for the primary signals (T1–T3: 0.478–0.503 on both
  datasets; descriptive rows down to 0.440); it breaks condition 2 on both datasets, together with DA-V2 on DDAD
  (T1 0.480, T3 0.496). DA-V2 and MoGe-2 ± fov stay near 0.5–0.6; Depth Pro is the only family where
  frame-to-frame change carries information.
- **Interpretation [hypothesis]:** consistent with the R1 finding that dev failures are mostly scene-level constant
  bias, which change signals cannot see by construction. Not tested further here.
- The three region choices (road, full image, fixed ROI) give almost the same AUROC, so the result is not an artefact
  of the road mask. T1-scaled (structure flicker) is lower than T1 in 12 of 14 rows; the exceptions are Depth Pro
  without f on DDAD (0.579 vs 0.528) and DA-V2 on KITTI (0.557 vs 0.553).
- **Post-hoc observation, not a claim:** Depth Pro+f T3 reaches 0.737 / 0.751 with within-scene AUROC 0.668 / 0.727
  and exceeds `b1_flip_median` on both datasets (+0.067 / +0.062 on each signal's own frames). It is one row, selected after seeing the table, on a model
  that S1 / S3 already monitor at > 0.9; it does not bear on the gate.

## 4. Consequence

P1a alone does not pass D-A26.3. Under D-A26.1 the P1 gate decision covers the whole pilot; the follow-up (P1b-lite,
P1c) and its stop rule are in `docs/p1/p1bc_plan.md` and D-A27. G5 (`docs/g5_self_consistency_related_work.md`) shows the
crop / zoom test of P1b has been published as a diagnostic (arXiv 2611.17903), so P1b's possible contribution is
limited to its use as a frame-level predictor.

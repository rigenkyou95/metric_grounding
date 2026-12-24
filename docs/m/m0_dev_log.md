# M0 development log

Every development run of M0 (plan `docs/m/m0_plan.md` v2) and every choice made before the config freeze.
"Smoke" runs are on a dirty tree and are not results. No 2D residual has been computed on a real frame.

## Step 1 runs (2026-12-24, label side only: LiDAR, calibration, timestamps, poses)

| Run (`outputs/`) | Content |
|---|---|
| `20261224-125146_m0_lidar_density_kitti`, `-125236_..._av2`, `-125407_..._ddad` | returns per square degree at elevations -8 to -1 deg: 17.5 / 14.1 / 36.7 (one middle frame per scene) |
| `20261224-125231_m0_lidar_density_ddad` | WRONG viewpoint (pose origin on the road); density 0; superseded |
| `20261224-125454_m0_labels_kitti_smoke` | WRONG image size order (all bins empty); superseded, a guard now stops such a run |
| `20261224-125453_..._ddad_smoke`, `-125454_..._av2_smoke`, `-125622_..._ddad_smoke`, `-125625_..._av2_smoke`, `-125715_..._kitti_smoke` | first complete smoke runs, including DDAD 000101 and AV2 27fba275 |
| `20261224-130255_m0_labels_kitti_smoke`, `-130254_..._ddad_smoke`, `-130255_..._av2_smoke` | final smoke of step 1 (adds the r* points and the front share) |
| `20261224-130424_m0_blind_review_smoke` | rendering check, 6 sheets; these clusters were seen and are not blind |

Two empty `..._m0_labels_{ddad,av2}_smoke` starts at 12:54 failed because two runs asked for the same run directory name.

## Choices where the plan was silent (label side)

1. N_exp = measured density x solid angle of a 0.3 m x 0.5 m target at the sensor range.
2. F1 also counts points of neighbour bins within 0.15 m lateral distance, so that a target split by a bin edge is
   not lost.
3. DDAD viewpoint: 0.4 m above the camera, used for beam angles only. The visibility-consistency estimate reproduces
   the AV2 sensor within 0.2 m but only bounds the KITTI one, so this is an approximation. Moving it by 0.3-1.0 m
   changes at most 2.5 % of the bins (4 scenes, 12 frames each).
4. F2 is skipped where the lowest beam of the sweep passes above 0.5 m height at the cluster (measured per sweep).
5. The label of a bin is the label of its FIRST candidate; r_next keeps the next clean return for sensitivity (b).
6. Path truth: a path needs at least 0.95 s of future poses; it is undecidable when a rejected cluster lies before
   the first clean obstacle.

## Choices where the plan was silent (method / evaluation functions, synthetic tests only)

7. Pixel floor of the FM profile: max(4, 0.1 x pixels of a 0.3 m x 0.5 m target at range r), on at least 2 rows.
8. Radial error starts at 10 % overestimate, "missed" above 50 %; a violating bin below 10 % is a support error.

## Changes after the user's review of the step 1 diff (2026-12-24, before the full label run)

- Neighbour window of F3 widened from [0.05, 0.15] to [0.04, 0.16] s. Measured on all 75 DDAD development scenes: 39
  scenes are 10 Hz with intervals 0.049999-0.150012 s, 60 of their 3,361 intervals fell outside the old window and none
  falls outside the new one. KITTI and AV2 neighbour counts do not change.
- **36 of the 75 DDAD scenes are 1 Hz** (intervals 0.5-1.5 s): F3 is not applicable there by design. The final DDAD smoke
  scenes 000000 and 000034 are both 1 Hz; 000101, run in the earlier smoke, is 10 Hz.
- F3 on 10 Hz DDAD (`20261224-131841_m0_labels_ddad_smoke`, scenes 000101 and 000084, 30 frames each): applicable to all
  2,420 candidates, 2,417 pass, 3 rejected (each also fails F1 or F2).
- Blind review in two distance strata (plan 2.5): r < 10 m 40 + 40, r >= 10 m 20 + 20, 40 sheets per rig. The 6 frames
  of the rendering check are excluded.

## To fix in step 3, before the M0-b freeze (user review; does not touch the labels)

- `PixelSupport.needed` (choice 7): pixels are counted inside one 1 deg bin, which is narrower than 0.30 m for r < 17.2 m.
  Use min(target_w_m, r * rad(bin_deg)) as the target width and add a test with a 0.75 m high obstacle at r = 4 m.
- `m0_probe.fit_transform`: accumulate the weighted covariance in blocks instead of holding three float64 copies of the
  4,608-column matrix (mathematically equivalent).

## Checks

- Ego compensation on real sweeps (static structure, median nearest-point distance, next sweep vs current sweep):
  KITTI 0.183 -> 0.047 m, DDAD 0.076 -> 0.021 m, AV2 0.233 -> 0.036 m and 0.159 -> 0.035 m.

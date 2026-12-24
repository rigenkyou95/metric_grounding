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

## M0-a full run and blind review (2026-12-24, clean at 8228cb8)

| Rig | Run (`outputs/`) | Frames | Bins clean / suspect / none (%) |
|---|---|---|---|
| KITTI | `20261224-131944_m0_labels_kitti` | 3,363 | 63.9 / 6.5 / 29.6 |
| DDAD | `20261224-133111_m0_labels_ddad` | 6,350 | 56.3 / 4.8 / 38.9 |
| AV2 | `20261224-135628_m0_labels_av2` | 10,000 | 60.8 / 5.1 / 34.1 |

Blind review `20261224-141013_m0_blind_review`: 120 clusters judged by Claude from the sheets; verdicts locked
(SHA256 `7d0b5880...83a7cf`) before the key was opened. Table: verdicts before the user's rulings (next section).

| | true | false | borderline | limit | result |
|---|---|---|---|---|---|
| rejected (60) | 46 (76.7 %) | 7 | 7 | true <= 20 % | **FAIL** (88.3 % with borderline against the rule) |
| kept (60) | 59 | 0 | 1 | false <= 5 % | pass (1.7 % with borderline against the rule) |

- Causes of the 46 wrong rejections: F1 only 36 (21 of them had >= 3 points but fewer than 10 % of the expected
  returns), F2 only 9, F1 + F3 1.
- F2 alone was wrong in 9 of 9 cases. All 5 rejected clusters judged floating noise fail F3; the other 2 false ones are
  grass banks above the road plane.
- The sheets show the points, so a very small cluster hints at a rejection; the review is not fully blind in that sense.
- `front_share` is NaN for 49 of 519,268 clean bins (empty image box); to be handled in step 3.

## Filter revision after the blind review (2026-12-24, the only one allowed by plan 2.5)

User spot check of 28 sheets: the FAIL stands. Rulings on the borderline cases: 052, 088, 115 are true obstacles; 009,
012, 013, 046 are roadside vegetation (not airborne noise); 045 (kept) leans false. Final counts: rejected 49 true
(81.7 %) / 7 false / 4 vegetation; kept 59 true / 1 false (1.7 %).

Changes (user decision):

- Reject only when **F3 fails and foot == 0**. F1 and F2 are recorded as diagnostics and never reject.
- F3 neighbour pool (bug fix): neighbour sweeps were cut by the image ROI and by the sector limits of the current frame,
  so real objects near 40 m, 3 m or the +-22 deg edges lost their match. Now no ROI, |theta| <= 25 deg, r in [1, 43] m,
  height [0.35, 2.15] m.
- `f3_n` 3 -> 1.

**Declared limit of the rule:** it removes only temporally isolated floating returns. It no longer stops persistent rain
or spray (AV2 27fba275, 12071817), and it does nothing in the 36 DDAD 1 Hz scenes (including 000029 and 000034), where F3
is not applicable. These 4 suspicious scenes stay in the primary analysis; their effect is shown by the planned
sensitivity row without them.

LiDAR-only count with the new code (PRELIMINARY, dirty tree; `outputs/20261224-160920_m0_f3_revision_count`, script stored
in the run). First candidates cannot change and the new rejected set is a subset of the old {F3 fails, foot == 0}, so
only the 907 frames holding such a bin were recomputed. Cells: clusters / scenes / frames.

| Rig | old rule, F3 fails and foot == 0: r < 10 m, r >= 10 m (clusters / scenes) | new rule, r < 10 m | new rule, r >= 10 m |
|---|---|---|---|
| KITTI | 45 / 16, 80 / 28 | 17 / 9 / 16 | 8 / 5 / 8 |
| DDAD | 17 / 9, 121 / 21 | 16 / 8 / 13 | 55 / 12 / 46 |
| AV2 | 525 / 60, 626 / 88 | 161 / 54 / 145 | 301 / 77 / 283 |

- 558 clusters in all: 0.02 % (KITTI), 0.04 % (DDAD) and 0.16 % (AV2) of the candidates. The labels are now close to
  unfiltered. AV2 12071817 holds 67 of them (its suspect bins drop from 2,032 to 67), 27fba275 holds 8.
- After removing the frames already seen in a review: KITTI 16 / 7, DDAD 11 / 46, AV2 141 / 281 frames (near / far).
- Clusters of the first review: 049 (trailer at 40.0 m) now passes (196 points in the new pool, 2 in the old one). Of the
  five floating-noise clusters 003, 019, 039, 120 have no neighbour point and are rejected; **081 has 1 point in both
  the old and the new pool, so it passes with f3_n = 1.** 058 and 080 (grass banks) pass as well.
- 4 of the 558 rejected clusters stand where the lowest beam cannot see the foot zone (foot == 0 there says nothing).
- Smoke of the real entry point, one full scene per rig (`20261224-161220_m0_labels_kitti_smoke`,
  `-161219_..._ddad_smoke`, `-161220_..._av2_smoke`): r_first, foot, F1 and F2 identical to the 8228cb8 runs; rejected
  bins 3 / 13 / 67, equal to the count above.
- No image was opened for this count.
- Second blind review, fixed by the user before any sampling: r < 10 m 30 + 30 (KITTI / DDAD / AV2 12 / 8 / 10 per kind),
  r >= 10 m 30 + 30 (6 / 12 / 12); frames seen before are excluded. Roadside vegetation and grass banks count as true
  obstacles (marked in the note); airborne noise, rain or spray, and drivable road points raised by a plane error count
  as false. `f3_n` stays 1.

## Second label run and blind review (2026-12-24, clean at d415e3c)

| Rig | Run (`outputs/`) | Frames | Bins clean / suspect / none (%) | rejected r < 10 m / >= 10 m |
|---|---|---|---|---|
| KITTI | `20261224-161839_m0_labels_kitti` | 3,363 (1 without scan) | 70.39 / 0.02 / 29.59 | 17 / 8 |
| DDAD | `20261224-162957_m0_labels_ddad` | 6,350 | 61.09 / 0.03 / 38.88 | 16 / 55 |
| AV2 | `20261224-165408_m0_labels_av2` | 10,000 | 65.82 / 0.10 / 34.08 | 161 / 301 |

Blind review `20261224-170642_m0_blind_review`: 120 clusters judged by Claude; verdicts locked (SHA256
`af5cfe82...f3be7`) before the key was opened. **Confirmed by the user** (2026-12-24: 22 spot-check sheets and four more far
rejected ones, 053, 093, 096, 117). The table holds the final counts: 094, first judged borderline, was ruled false.

| | true | false | borderline | limit | result |
|---|---|---|---|---|---|
| rejected (60) | 0 | 60 | 0 | true <= 20 % | **pass** |
| kept (60) | 58 | 2 | 0 | false <= 5 % | **pass** (3.3 %) |

- Kept but false: 109, spray behind a vehicle at 6.6 m in DDAD 000034 (1 Hz, no filter there): the declared limit.
- Kept but false (user ruling): 094 (KITTI), one point 0.3 m beside a retroreflective sign: halo of the sign.
- Limits of this review: rejected clusters are 1-3 isolated points, so the sheets reveal the kind almost always; the
  review is hardly blind for them. The kept group is spread over scenes, so it does not estimate the share of rain in
  the suspicious scenes.
- `front_share` is NaN for 103 clean bins (KITTI 4, DDAD 23, AV2 76); to be handled in step 3.

## Step 3: residual-side code and freeze (2026-12-24, synthetic data only)

**No 2D residual was computed on a real frame.** The code ran on synthetic scenes and random arrays. On the real inputs
only paths, SHA256 values, frame lists and array shapes were checked: 35 / 75 / 100 scenes, 3,363 / 6,350 / 10,000
frames, labels = cache = features frame by frame.

The three fixes recorded above:

- `PixelSupport.needed` uses the width min(target_w_m, r rad(bin_deg)). Test: an obstacle 0.75 m high at 4 m (0.25 m of
  it inside the height band) is found in every full bin at fx = 320, 450 and 600.
- `m0_probe.fit_transform` accumulates the weighted covariance block by block. Test: equal to the direct formula, and the
  memory peak stays below one float64 copy of the tokens.
- `front_share` = NaN counts as not occluded (class 1 of the decomposition) and is counted in `decision.json`, the
  manifest and the log. Re-counted from the label runs: 103 clean bins in all.

New files: entry points `run_m0_profiles.py`, `run_m0_probe.py`, `run_m0_eval.py`; `verify/m0_method.py` (method side, no
import of `metric_grounding.eval`), `eval/m0_fit.py`, `eval/m0_rows.py`, `utils/pinned_runs.py`; tests
`test_m0_residual.py`, `m0_guard_worker.py`. The choices where the plan was silent are in `m0_preregistration.md`,
Section 3.

What the synthetic end-to-end test shows: with one of two boxes 35 % too far in the FM and only a token channel marking
it, row (ii) needs lambda = log 1.35, probe T recovers the oracle's free area and probe G does not; the decomposition
puts all violations into class 3. This checks the code, not the hypothesis.

Timing on random arrays of real size (one process): profile 54 ms per frame; transform fit 20 s for 60,000 bins x 4,608
token values; path checks 25 ms per scene and row.

Revision after the user's review of the step 3 diff (2026-12-24, before the freeze; synthetic data only):

- Bootstrap of every U_area gain (G4, main table, sensitivity rows): paired over scenes, both rows re-calibrated inside
  every resample. Loss and U_area curves are cached per scene on a lambda grid of step 0.002 plus the exact pool lambdas.
  The fixed-lambda interval is kept as a reference column. Reason (user): the gain of probe T comes mostly from
  lambda_T < lambda_road, so a fixed lambda makes the lower limit optimistic.
- L_fan: violation rate per arc first, then the mean over the arcs that meet an obstacle in the scene; strongly curved
  arcs hit the roadside in many frames and would dilute the straight ones.
- Approved unchanged: the three fixes, leak protection, GT guard, V2 on 630 frames, no KITTI +-38 deg row.

## Step 4: the pre-registered run (2026-12-24, commit aeb075d, clean tree)

One serial run of the seven entry points, no re-run and no change. V2: 630 of 630 frames bitwise equal. Decision:
**stop** (G1 and G2 pass, G3 and G4 fail, no rig reaches G5). Results: `docs/m/m0_results.md`.

- profiles: `20261224-233543_m0_profiles_kitti`, `20261224-233611_m0_profiles_ddad`, `20261224-233802_m0_profiles_av2`
- probes: `20261224-234118_m0_probe_kitti`, `20261224-234250_m0_probe_ddad`, `20261224-234412_m0_probe_av2`
- evaluation: `20261224-234535_m0_eval`

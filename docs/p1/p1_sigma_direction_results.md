# P1 sigma direction check: results (DDAD dev, descriptive)

Status: **verified result, descriptive only** (2026-12-15). Plan: `docs/p1/p1bc_plan.md` Section 1.2; D-A20c note in
`docs/decisions.md`. No frozen verdict (V0, E3, R1, R2, P1a) is changed.

Run: `outputs/20261215-225647_p1_sigma_direction_dev` (clean commit 4d3aeab; 75 scenes, 6,350 frames, UniDepthV2 RGB
and +K; CPU only). T0 passed: 25,400 full-frame correlations equal R1 `sigma_rho_scaled` / `sigma_rho_raw` (|diff| = 0).

## 1. Verdict of the declared rule: **undetermined** (both variants)

Band medians of rho_lin = Spearman(sigma, median-aligned metre error), with scene-bootstrap 95 % CI:

| Band (gt) | RGB | +K |
|---|---|---|
| 1–10 m | −0.211 [−0.252, −0.169] | −0.174 [−0.222, −0.126] |
| 10–20 m | −0.043 [−0.078, −0.007] | −0.023 [−0.058, +0.013] |
| 20–40 m | +0.157 [+0.121, +0.189] | +0.153 [+0.120, +0.190] |
| 40–80 m | +0.113 [+0.083, +0.140] | +0.115 [+0.085, +0.142] |

Two bands positive and one or two negative, so neither "uncertainty" (≥ 3 positive) nor "reversed" (≥ 3 negative).

## 2. Other per-frame medians (CI)

| Quantity | RGB | +K |
|---|---|---|
| rho_lin, full frame | −0.333 [−0.382, −0.282] | −0.307 [−0.358, −0.248] |
| rho_log_s (R1 `sigma_rho_scaled`) | −0.123 [−0.170, −0.073] | −0.099 [−0.152, −0.049] |
| rho_log_raw (R1 `sigma_rho_raw`) | −0.044 [−0.090, +0.012] | −0.144 [−0.185, −0.100] |
| rho_depth = Spearman(sigma, gt) | −0.654 [−0.692, −0.607] | −0.623 [−0.668, −0.563] |
| rho_log_s per band 1–10 / 10–20 / 20–40 / 40–80 m | +0.070 / +0.057 / +0.172 / +0.179 | +0.102 / +0.066 / +0.160 / +0.174 |

Within every depth band the |log| error after the frame oracle scale rises with sigma (all four band CIs above 0, both
variants); over the whole frame it falls, because sigma falls with depth (rho_depth ≈ −0.65, consistent with the
earlier −0.67).

## 3. Tails and segments

Per-frame medians (CI omitted, all narrow except the middle segment):

| sigma segment | pixel share RGB / +K | median aligned error (m) RGB / +K | median \|log\| error after s* RGB / +K |
|---|---|---|---|
| sigma ≤ 0 | 98.1 % / 98.0 % | 0.40 / 0.38 | 0.019 / 0.019 |
| 0 < sigma ≤ 0.5 | 1.5 % / 1.5 % | 1.50 / 2.07 | 0.080 / 0.092 |
| sigma > 0.5 | 0.2 % / 0.3 % | 10.05 / 9.44 | 0.340 / 0.320 |

Pooled over all pixels (plan 1.2 item 6; from the 2-D histograms, see the bin note below), median aligned error per
segment: RGB 0.43 / 0.30 / 7.91 m, +K 0.42 / 0.49 / 8.22 m (sigma ≤ 0 / middle / > 0.5). The middle segment is not
above the bulk when pooled (RGB), unlike the per-frame medians.

Pooled over all pixels: the sigma histogram has **one peak** (declared rule; no bimodality). The pooled decile curve of
the aligned metre error is **not monotone** (one sign change): it falls from the lowest to the ninth decile
(RGB 1.01 → 0.20 m) and rises in the top decile (0.23 m); the |log| error curve has the same shape (0.029 → 0.015, then
0.020). The top decile starts at sigma ≈ −0.11 and contains the sigma > 0 pixels (pooled share 3.2 % RGB, 3.3 % +K).

Bin note: the pooled segments are cut on the 0.01 sigma bins with `searchsorted(..., side="right")`
(`scripts/run_p1_sigma_direction.py` L207–208), so the bin [0.00, 0.01) is counted in the sigma ≤ 0 segment and
[0.50, 0.51) in the middle one. The pooled shares 3.2 % / 3.3 % above are therefore sigma ≥ 0.01; with the cut at
0.00 they are 3.5 % / 3.6 %. The per-frame segments of the table are exact. Not re-run.

## 4. Reading [hypothesis]

- Released sigma is almost always ≤ 0 (98 % of pixels). In that bulk its main structure is depth (near pixels have
  higher sigma), which is why the full-frame correlation with metre error is negative and the declared rule gives
  "undetermined".
- Within depth bands sigma does rank the scale-free (|log|) error in the expected direction, weakly (Spearman
  0.06–0.18), and the small positive tail (sigma > 0, 1.7–3.3 % of pixels, per frame or pooled) marks larger errors: median
  1.5–2.1 m for 0 < sigma ≤ 0.5 and about 10 m (|log| about 0.33) for sigma > 0.5, against 0.4 m in the bulk. So sigma behaves like an uncertainty mainly in its tail, mixed with a depth term in the bulk; it is
  not a clean regressor of either the paper's metric log error or the repository's aligned metre error.
- Consequence for the frozen uses (V0 S2, R1 / R2 sigma rows, H6): their orientation ("larger sigma = more error") is
  supported only for the extreme tail (sigma > 0, roughly the top 2–3 % of a frame, i.e. p98 and above). The frame
  p90 (pooled about −0.11) still lies inside the sigma ≤ 0 bulk and is affected by the depth term, as are frame means.
  This is a footnote, not a re-analysis.
- For P1c (plan 3.1): the probe uses `depth_features`, not sigma; nothing in this check changes the P1c design.

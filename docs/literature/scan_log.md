# Literature scan log

One entry per scan, newest last. Each entry: date, queries, sources, snowball, papers added
(arXiv ID or venue), and what could not be accessed.

## 2026-12-10 — metric FM bias, extrinsic correction, temporal scale (`lit_scan_20261210.md`)

Context: route "training-free test-time correction of metric depth FMs from extrinsics";
gaps G1 (protocol conflict with arXiv 2611.20518), G2 (extrinsic channel), G3 (video, causal).
Earlier related-work search: `docs/blueprint_a_related_work.md` Section 6 (2026-12-08).

**Web searches** (WebSearch; standard unless marked extended):
1. "On-site adaptation for monocular depth estimation" BMVC 2023 Li
2. DyFN CVPR 2026 monocular depth
3. BenchDepth benchmark depth foundation models downstream tasks arXiv
4. camera height ground plane metric scale correction depth foundation model training-free 2026 arXiv (extended)
5. test-time adaptation metric depth foundation model driving scale bias calibration arXiv 2026 (extended)
6. temporal scale drift metric depth video driving streaming causal scale consistency arXiv 2026 (extended)
7. online camera pitch estimation road plane monocular depth foundation model self-calibration 2026 (extended)
8. metric depth evaluation protocol KITTI Garg crop improved ground truth discrepancy foundation models aspect ratio padding (extended)
9. extrinsic calibration self-supervision depth foundation model ground plane scale recovery zero-shot metric depth rescaling (extended)
10. "Geometry-Guided Depth Correction for Metric Relative Pose Estimation"
11. metric depth foundation model frame-to-frame scale fluctuation driving video UniDepth Metric3D temporal consistency online correction (extended)
12. road plane known camera height rescale UniDepth Depth Pro MoGe KITTI zero-shot metric depth improvement geometric prior inference-time (extended)
13. PALMS+ modular image-based floor plan localization depth foundation model arXiv

The task's query list maps onto these as follows: "metric depth FM scale bias / calibration /
intrinsics" → 5, 8; "test-time adaptation metric depth / zero-shot metric depth rescaling" →
5, 9, 12; "camera height ground plane metric scale" → 4, 12; "extrinsic calibration
self-supervision" → 9; "online camera pitch estimation road plane" → 7; "temporal consistency
/ streaming scale drift" → 6, 11; "evaluation protocol KITTI Garg crop GT definition" → 8.
Sources were reached through the search tool (arXiv, CVF open access, Hugging Face, project
pages); OpenReview and Google Scholar were not queried directly.

**Snowball** (Semantic Scholar Graph API, `citations` and `references`, limit 500):
- 2611.20518: 0 citations, 0 references indexed (too recent).
- 2610.24607: 0 citations; 41 references (2025+ items: CAPA 2602.14751, DA3 2511.10647,
  MapAnything 2509.13414, ETA 2508.05989, π3, MoGe-2, Depth Anything with Any Prior, ProtoDepth,
  VGGT, UniDepthV2, zero-shot depth completion 2502.06338, Fast3R, VDA) — all depth-completion
  or FM papers already known or low relevance.
- 2512.04303: 1 citation (CARD 2605.05014); 53 references (all pre-2026, known).
- 2412.06080: 5 citations (Prompt Bins Learning 2026; Geometry-Guided Depth Correction for
  Metric Relative Pose Estimation 2026; CARD; Gamma-from-Mono; an FM-era MDE survey 2025);
  53 references.
- Several calls hit HTTP 429 and were retried after a pause; all listed results are from
  successful calls.

**Full or partial texts read** (arXiv HTML unless noted): 2611.20518 (full), 2611.17903 (TeX
source, full), 2610.24607, 2512.04303, 2412.06080, 2604.01791, 2605.25308, 2306.17253,
2009.07714, 2507.02546, 2502.20110, 2410.02073, 2501.12375, 2610.16945, 2612.12897, 2511.09724
(partial as stated in the scan). Code / config read: `microsoft/MoGe` `configs/eval/moge2.json`,
`configs/eval/benchmarks/kitti.json`, `docs/eval.md`, `moge/test/dataloader.py`,
`moge/test/metrics.py` (main branch, fetched 2026-12-10); Hugging Face dataset card
`Ruicheng/monocular-geometry-evaluation`.
**Abstract only:** 2610.12423, 2606.02379 (+Sec. 1), 2507.15321, 2504.07093, 2606.31488,
2611.39837, 2601.01457, 2312.06021, 2607.11588, 2612.03732, 2605.05014, 2608.04917, 2611.35174,
2610.16749, 2412.14103, 2509.08159; CVF abstract page of Song & Chandraker CVPR 2014.

**Not accessible:** BMVC 2023 "On-Site Adaptation for Monocular Depth Estimation with a Static
Camera" (Li, Poggi, Tosi, Mattoccia) — cris.unibo.it and dblp served bot checks (not
bypassed), BMVC proceedings URLs did not resolve; "Geometry-Guided Depth Correction for Metric
Relative Pose Estimation" (ACM DOI only).

**Added papers** (new relative to `blueprint_a_related_work.md`): 2611.20518, 2611.17903,
2610.24607, 2605.25308, 2610.12423, 2507.15321, 2606.02379, 2306.17253, 2507.02546,
2502.20110, 2410.02073, 2501.12375, 2612.12897, 2511.09724, 2607.11588, 2504.07093, and the
low-relevance list of `lit_scan_20261210.md` Section 4. Re-read with new detail: 2512.04303,
2412.06080, 2604.01791, 2009.07714, 2610.16945, Song & Chandraker 2014.

**Not done:** no experiment; the MoGe KITTI evaluation zip was not downloaded, so the GT type
of the 652-image KITTI set remains [推测].

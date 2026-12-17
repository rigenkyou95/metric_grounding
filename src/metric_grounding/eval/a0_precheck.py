"""A0 pre-checks, evaluation side (plan ``docs/a0/a0_precheck_plan.md`` v2, D-A28).

A0-1 (common hard frames vs GT artefacts) and A0-2 (epipolar structure probe) helpers. Conventions:

- scale-aligned AbsRel: prediction and GT clipped to [lo, hi], ``s* = median(g / p)`` on the clipped
  values, the scaled raw prediction clipped again (identical to ``eval/failure_decomp`` and the E3 /
  R2 ``abs_rel_oracle_s``);
- "top 10 %" of a point set = the ``ceil(0.1 n)`` largest values (stable sort);
- "mass" of a top set = the sum of |g| over it;
- Spearman correlations are NaN below 3 finite pairs or for a constant input.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from metric_grounding.eval.failure_decomp import TYPE_CODES, failure_types


# ----------------------------------------------------------------------------------------- basics

def top_mask(values: np.ndarray, fraction: float) -> np.ndarray:
    """Boolean mask of the ``ceil(fraction * n)`` largest values (stable order; NaN never selected)."""
    v = np.asarray(values, dtype=np.float64)
    out = np.zeros(v.shape, dtype=bool)
    fin = np.flatnonzero(np.isfinite(v))
    if fin.size == 0:
        return out
    k = max(1, int(math.ceil(fraction * fin.size - 1e-12)))
    order = fin[np.argsort(-v[fin], kind="stable")]
    out[order[:k]] = True
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok]).correlation)


def abs_rel_scale(pred: np.ndarray, gt: np.ndarray, lo: float = 1.0, hi: float = 80.0) -> Tuple[float, float]:
    """(scale-aligned AbsRel, s*) on paired values (module docstring)."""
    pred = np.asarray(pred, dtype=np.float64)
    p, g = np.clip(pred, lo, hi), np.clip(np.asarray(gt, dtype=np.float64), lo, hi)
    s = float(np.median(g / p))
    return float(np.mean(np.abs(np.clip(s * pred, lo, hi) - g) / g)), s


def centered_log_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.log(np.asarray(a, dtype=np.float64)) - np.log(np.asarray(b, dtype=np.float64))
    return x - np.median(x)


def mass_share(abs_g: np.ndarray, top: np.ndarray, sel: np.ndarray) -> float:
    """Share of the |g| mass of the top set that lies on ``sel``."""
    m = float(np.sum(abs_g[top]))
    return float(np.sum(abs_g[top & sel]) / m) if m > 0 else float("nan")


# ----------------------------------------------------------------------------- common hard frames

def common_hard_frames(main_raw, main_scale, main_affine, tau: float, cross_scale: Mapping[str, np.ndarray],
                       quantile: float = 80.0, min_votes: int = 2) -> Dict[str, object]:
    """Plan Section 2: structure-type q80 failure of the main variant AND >= ``min_votes`` cross variants
    with ``abs_rel_scale`` above their own dev percentile ``quantile`` (numpy linear)."""
    raw = np.asarray(main_raw, dtype=np.float64)
    types = failure_types(raw > tau, np.asarray(main_scale) > tau, np.asarray(main_affine) > tau)
    structure = types == TYPE_CODES["structure"]
    q = {v: float(np.percentile(np.asarray(a, dtype=np.float64), quantile)) for v, a in cross_scale.items()}
    votes = np.zeros(raw.shape, dtype=np.int64)
    for v, a in cross_scale.items():
        votes += (np.asarray(a, dtype=np.float64) > q[v]).astype(np.int64)
    return {"q80_fail": raw > tau, "structure": structure, "votes": votes, "cross_q": q,
            "hard": structure & (votes >= min_votes)}


def largest_remainder(counts: Mapping[str, int], total: int) -> Dict[str, int]:
    """Allocate ``total`` proportionally to ``counts`` (largest remainder; ties by key order)."""
    keys = sorted(counts)
    n = sum(counts[k] for k in keys)
    quota = {k: total * counts[k] / n for k in keys}
    out = {k: int(math.floor(quota[k])) for k in keys}
    rest = total - sum(out.values())
    for k in sorted(keys, key=lambda k: (-(quota[k] - out[k]), keys.index(k)))[:rest]:
        out[k] += 1
    return out


def equally_spaced(items: Sequence, k: int) -> List:
    """``k`` items equally spaced in order (first and last included when k >= 2)."""
    n = len(items)
    if k >= n:
        return list(items)
    if k == 1:
        return [items[(n - 1) // 2]]
    idx = np.round(np.linspace(0, n - 1, k)).astype(int)
    if len(set(idx.tolist())) != k:
        raise ValueError("equally spaced indices collide")
    return [items[i] for i in idx]


# ----------------------------------------------------------------------------- A0-1 indicators

def discontinuity_mask(gt: np.ndarray, valid: np.ndarray, window: int = 5, ratio: float = 1.25) -> np.ndarray:
    """Valid GT pixels with another valid GT pixel in the ``window`` x ``window`` neighbourhood whose
    depth ratio max(a/b, b/a) exceeds ``ratio``."""
    g = np.where(valid, np.asarray(gt, dtype=np.float64), np.nan)
    h, w = g.shape
    r = window // 2
    pad = np.pad(g, r, constant_values=np.nan)
    out = np.zeros((h, w), dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dy == 0 and dx == 0:
                    continue
                nb = pad[r + dy: r + dy + h, r + dx: r + dx + w]
                q = np.maximum(g / nb, nb / g)
                out |= np.isfinite(q) & (q > ratio)
    return out & valid


def indicators_i123(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, lo: float, hi: float,
                    top_fraction: float, disc_window: int, disc_ratio: float, bleed_ratio: float,
                    far_m: float) -> Dict[str, float]:
    """I1-I3 of one frame (plan 3.3) on the pixels ``valid`` (2D mask, GT and prediction paired)."""
    p = np.asarray(pred, dtype=np.float64)[valid]
    g_raw = np.asarray(gt, dtype=np.float64)[valid]
    ars, s = abs_rel_scale(p, g_raw, lo, hi)
    ps, g = np.clip(s * p, lo, hi), np.clip(g_raw, lo, hi)
    r = np.log(ps / g)
    top = top_mask(np.abs(r), top_fraction)
    disc = discontinuity_mask(gt, valid, disc_window, disc_ratio)[valid]
    return {"n_valid": int(valid.sum()), "n_top": int(top.sum()), "abs_rel_scale": ars, "s_star": s,
            "I1": float(disc[top].mean()), "I2": float((disc & (g / ps > bleed_ratio))[top].mean()),
            "I3": float((g_raw > far_m)[top].mean()), "disc_frac_all": float(disc.mean()),
            "far_frac_all": float((g_raw > far_m).mean())}


def _ratio(a: float, b: float) -> float:
    return a / b if b > 0 else float("nan")


def shift_map(a: np.ndarray, dy: int, dx: int, fill: float = np.nan) -> np.ndarray:
    """``out[y, x] = a[y + dy, x + dx]``; ``fill`` where (y + dy, x + dx) leaves the image."""
    a = np.asarray(a, dtype=np.float64)
    h, w = a.shape
    out = np.full((h, w), fill)
    ys, ye = max(0, -dy), min(h, h - dy)
    xs, xe = max(0, -dx), min(w, w - dx)
    if ys < ye and xs < xe:
        out[ys:ye, xs:xe] = a[ys + dy: ye + dy, xs + dx: xe + dx]
    return out


def any_in_window(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """True where ``mask`` is True anywhere in the (2 radius + 1)^2 window (outside = False)."""
    m = np.asarray(mask, dtype=bool)
    out = np.zeros_like(m)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            out |= shift_map(m.astype(np.float64), dy, dx, 0.0) > 0
    return out


def i4_family(pred: np.ndarray, raw: np.ndarray, ann: np.ndarray, base: np.ndarray, lo: float, hi: float,
              top_fraction: float, min_pixels: int, ann_shift: Tuple[int, int] = (1, 1)) -> Dict[str, float]:
    """I4, I4-intersection, deletion effect and I4b of one KITTI frame (plan 3.3; user 2026-12-16).

    ``base``: crop and prediction validity (2D); V_raw = base & lo < raw < hi; V_ann = base & lo < ann < hi.
    Each AbsRel uses its own oracle scale.

    - I4 compares two independent pixel sets and uses ``ann`` unshifted.
    - The pixel-paired quantities use the aligned annotated map ``A[y, x] = ann[y + dy, x + dx]`` with
      ``(dy, dx) = ann_shift``: our monodepth2 GT writes a point projected at (u, v) to
      (round(u) - 1, round(v) - 1), so raw[y, x] corresponds to ann[y + 1, x + 1]. Raw pixels whose aligned
      position leaves the image are dropped from these quantities.
      - I4_inter, delete_effect: on V_raw & lo < A < hi;
      - I4b: T = top ``top_fraction`` of |r| under raw GT; deleted = A == 0; I4b = deleted share in T /
        deleted share on all raw pixels;
      - I4b_nb (3 x 3 control): deleted = no annotated value > 0 in the 3 x 3 window around the aligned
        position (tolerates a 1-px jitter of the multi-frame annotation).
    """
    nan = float("nan")
    raw = np.asarray(raw, dtype=np.float64)
    ann = np.asarray(ann, dtype=np.float64)
    v_raw = base & (raw > lo) & (raw < hi)
    v_ann = base & (ann > lo) & (ann < hi)
    A = shift_map(ann, int(ann_shift[0]), int(ann_shift[1]))
    inside = np.isfinite(A)
    near = any_in_window(np.where(inside, A, 0.0) > 0, 1)
    vp = v_raw & inside
    inter = vp & (A > lo) & (A < hi)
    keys = ["ars_raw", "ars_ann", "ars_inter_raw", "ars_inter_ann", "I4", "I4_inter", "delete_effect",
            "I4b_top_deleted", "I4b_all_deleted", "I4b", "I4b_nb_top_deleted", "I4b_nb_all_deleted", "I4b_nb"]
    out = {"n_raw": int(v_raw.sum()), "n_ann": int(v_ann.sum()), "n_paired_raw": int(vp.sum()),
           "n_inter": int(inter.sum()), **{k: nan for k in keys}}
    if out["n_raw"] < min_pixels:
        return out
    out["ars_raw"] = abs_rel_scale(pred[v_raw], raw[v_raw], lo, hi)[0]
    if out["n_ann"] >= min_pixels:
        out["ars_ann"] = abs_rel_scale(pred[v_ann], ann[v_ann], lo, hi)[0]
        out["I4"] = _ratio(out["ars_ann"], out["ars_raw"])
    if out["n_paired_raw"] >= min_pixels:
        _, s = abs_rel_scale(pred[vp], raw[vp], lo, hi)
        pr = np.asarray(pred, dtype=np.float64)[vp]
        r = np.log(np.clip(s * pr, lo, hi) / np.clip(raw[vp], lo, hi))
        top = top_mask(np.abs(r), top_fraction)
        for tag, deleted in (("", A[vp] == 0), ("_nb", ~near[vp])):
            out[f"I4b{tag}_top_deleted"] = float(deleted[top].mean())
            out[f"I4b{tag}_all_deleted"] = float(deleted.mean())
            out[f"I4b{tag}"] = _ratio(out[f"I4b{tag}_top_deleted"], out[f"I4b{tag}_all_deleted"])
    if out["n_inter"] >= min_pixels:
        out["ars_inter_raw"] = abs_rel_scale(pred[inter], raw[inter], lo, hi)[0]
        out["ars_inter_ann"] = abs_rel_scale(pred[inter], A[inter], lo, hi)[0]
        out["I4_inter"] = _ratio(out["ars_inter_ann"], out["ars_inter_raw"])
        out["delete_effect"] = _ratio(out["ars_inter_raw"], out["ars_raw"])
    return out


def alignment_stats(raw: np.ndarray, ann: np.ndarray, valid_raw: np.ndarray, shift: int = 1,
                    tol_m: float = 0.05) -> Dict[Tuple[int, int], Dict[str, float]]:
    """T0-ann (user 2026-12-16): for each shift (dy, dx) in [-shift, shift]^2, pairing raw[y, x] with
    ann[y + dy, x + dx]:

    - ``n_hit``: raw valid and annotated value > 0;
    - ``med_diff``: median(ann - raw) over the hits (raw = Velodyne x, ann = camera Z: a lever-arm offset);
    - ``n_agree``: hits with |ann - raw - med_diff| < ``tol_m`` (agreement after removing the frame offset).
    """
    raw = np.asarray(raw, dtype=np.float64)
    out = {}
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            A = shift_map(ann, dy, dx)
            m = valid_raw & np.isfinite(A) & (A > 0)
            d = A[m] - raw[m]
            md = float(np.median(d)) if d.size else float("nan")
            out[(dy, dx)] = {"n_hit": int(m.sum()), "med_diff": md,
                             "n_agree": int((np.abs(d - md) < tol_m).sum()) if d.size else 0}
    return out


def best_alignment(pooled: Mapping[str, Mapping[str, float]], expected: Tuple[int, int]) -> Dict[str, object]:
    """Best shift by de-biased agreement fraction (ties: more agreeing pixels), cross-checked with the hit
    count; ``blocked`` unless both pick ``expected``. ``pooled`` maps "dy,dx" -> {n_hit, n_agree}."""
    frac = {k: (v["n_agree"] / v["n_hit"] if v["n_hit"] else float("nan")) for k, v in pooled.items()}
    best = max(frac, key=lambda k: (-1.0 if not np.isfinite(frac[k]) else frac[k], pooled[k]["n_agree"]))
    hit_best = max(pooled, key=lambda k: pooled[k]["n_hit"])
    exp = f"{expected[0]},{expected[1]}"
    return {"agreement_by_shift": frac, "best_shift": best, "hit_argmax": hit_best, "expected_shift": exp,
            "blocked": not (best == exp and hit_best == exp)}


# ----------------------------------------------------------------------------- A0-2 evaluation

def grid_hits(gt: np.ndarray, rows: np.ndarray, cols: np.ndarray, lo: float, hi: float):
    """(mask, values) of exact GT hits on the grid (row-major grid order; no interpolation)."""
    v = np.asarray(gt, dtype=np.float64)[np.ix_(np.asarray(rows), np.asarray(cols))].ravel()
    return (v > lo) & (v < hi), v


def bin_index(values: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Bin k for edges[k] <= value < edges[k + 1], last bin open; -1 below edges[0] or non-finite."""
    v = np.asarray(values, dtype=np.float64)
    k = np.searchsorted(np.asarray(edges, dtype=np.float64), v, side="right") - 1
    k[~np.isfinite(v)] = -1
    return k


def epipolar_frame_eval(d_grid: np.ndarray, gt_grid: np.ndarray, hit: np.ndarray, geom: Mapping[str, np.ndarray],
                        cycle: np.ndarray, u_info: np.ndarray, u0: np.ndarray, v0: np.ndarray,
                        epipole: Sequence[float], cfg: Mapping) -> Dict[str, float]:
    """E1, E3, E4 and the P-set diagnostics of one non-abstained frame and one variant (plan 4.2).

    ``d_grid``, ``gt_grid``, ``hit``, ``cycle``, ``u_info``, ``u0``, ``v0`` and the geometry arrays share the
    row-major grid order. H = hit & finite D > 0; P = H & well-conditioned. E1 / E4 / ``abs_rel_oracle_s_wc``
    need |P| >= ``min_paired`` (else ``small_P`` = 1 and they are NaN).
    """
    nan = float("nan")
    lo, hi = float(cfg["gt_range"]["lo"]), float(cfg["gt_range"]["hi"])
    with np.errstate(invalid="ignore"):
        dok = np.isfinite(d_grid) & (d_grid > 0)
    H = hit & dok
    wc = np.asarray(geom["well_conditioned"])
    P = H & wc
    out: Dict[str, float] = {"n_H": int(H.sum()), "n_P": int(P.sum()), "small_P": 0, "e1_rho": nan,
                             "oracle_ratio": nan, "r_fm_med": nan, "r_oracle_med": nan,
                             "abs_rel_oracle_s_wc": nan}
    if out["n_P"] >= int(cfg["min_paired"]):
        z = np.asarray(geom["z_tri"])[P]
        r = np.abs(centered_log_ratio(d_grid[P], z))
        g = np.abs(centered_log_ratio(d_grid[P], gt_grid[P]))
        ro = np.abs(centered_log_ratio(gt_grid[P], z))
        out["e1_rho"] = spearman(r, g)
        out["r_fm_med"], out["r_oracle_med"] = float(np.median(r)), float(np.median(ro))
        out["oracle_ratio"] = out["r_oracle_med"] / out["r_fm_med"] if out["r_fm_med"] > 0 else nan
        out["abs_rel_oracle_s_wc"] = abs_rel_scale(d_grid[P], gt_grid[P], lo, hi)[0]
        par = np.asarray(geom["parallax_deg"])[P]
        de = np.hypot(u0[P] - epipole[0], v0[P] - epipole[1])
        for name, vals, edges in (("par", par, cfg["parallax_bins_deg"]), ("epi", de, cfg["epipole_bins_px"])):
            k = bin_index(vals, edges)
            for j in range(len(edges)):
                sel = k == j
                out[f"e1_{name}{j}_n"] = int(sel.sum())
                out[f"e1_{name}{j}_rho"] = spearman(r[sel], g[sel]) if sel.sum() >= int(cfg["min_bin_points"]) else nan
    else:
        out["small_P"] = 1
    if out["n_H"] >= 3:
        gh = np.abs(centered_log_ratio(d_grid[H], gt_grid[H]))
        top = top_mask(gh, float(cfg["top_fraction"]))
        cons = np.asarray(geom["consistent"])[H]
        inl = np.asarray(geom["inlier"])[H]
        out["share_wc"] = mass_share(gh, top, wc[H])
        out["share_low_parallax"] = mass_share(gh, top, inl & ~wc[H])   # inliers not well-conditioned
        out["share_outlier"] = mass_share(gh, top, cons & ~inl)
        out["share_inconsistent"] = mass_share(gh, top, ~cons)
        out["frac_top_inconsistent"] = float((~cons)[top].mean())
        out["rho_cycle"] = spearman(np.asarray(cycle)[H], gh)
        out["rho_info"] = spearman(np.asarray(u_info)[H], gh)
    else:
        for k in ("share_wc", "share_low_parallax", "share_outlier", "share_inconsistent", "frac_top_inconsistent", "rho_cycle",
                  "rho_info"):
            out[k] = nan
    return out


def oracle_ann_ratio(d_grid: np.ndarray, ann_grid: np.ndarray, geom: Mapping[str, np.ndarray], lo: float,
                     hi: float, min_paired: int) -> float:
    """E4 contrast: median |r_oracle| / median |r_FM| on well-conditioned grid points with exact
    annotated-GT hits."""
    with np.errstate(invalid="ignore"):
        P = (np.asarray(geom["well_conditioned"]) & (ann_grid > lo) & (ann_grid < hi)
             & np.isfinite(d_grid) & (d_grid > 0))
    if P.sum() < min_paired:
        return float("nan")
    z = np.asarray(geom["z_tri"])[P]
    rf = float(np.median(np.abs(centered_log_ratio(d_grid[P], z))))
    ro = float(np.median(np.abs(centered_log_ratio(ann_grid[P], z))))
    return ro / rf if rf > 0 else float("nan")


def within_group_median_spearman(x: np.ndarray, y: np.ndarray, groups: Sequence[str],
                                 include: Iterable[str]) -> Tuple[float, Dict[str, float]]:
    """Median over the included groups of the within-group Spearman, and the per-group values."""
    x, y, groups = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), np.asarray(groups)
    per = {gname: spearman(x[groups == gname], y[groups == gname]) for gname in include}
    vals = [v for v in per.values() if np.isfinite(v)]
    return (float(np.median(vals)) if vals else float("nan")), per


def p3_included_drives(n_valid: Mapping[str, int], n_total: Mapping[str, int], min_frames: int,
                       min_fraction: float) -> List[str]:
    return sorted(d for d in n_total if n_valid.get(d, 0) >= min_frames
                  and n_valid.get(d, 0) / n_total[d] >= min_fraction)


def a0_2_verdict(p: Mapping[str, object]) -> str:
    """'pass' if P1-P4 all hold, 'fail' if P1 or P3 is False, else 'partial' (None = undecidable)."""
    if p["P1"] is False or p["P3"] is False:
        return "fail"
    if all(p[k] is True for k in ("P1", "P2", "P3", "P4")):
        return "pass"
    return "partial"


def a0_1_verdict(share_r: float, share_g: float, i4_median: float) -> str:
    """Plan 3.5: pass if R-share >= 0.5 and KITTI peer-group I4 median >= 0.7; fail if G-share >= 0.5 or the
    I4 median < 0.5; otherwise partial."""
    if share_g >= 0.5 or i4_median < 0.5:
        return "fail"
    if share_r >= 0.5 and i4_median >= 0.7:
        return "pass"
    return "partial"


def i4_leverarm_corrected(pred: np.ndarray, raw: np.ndarray, ann: np.ndarray, base: np.ndarray, lo: float,
                          hi: float, min_pixels: int, ann_shift: Tuple[int, int] = (1, 1)) -> Dict[str, float]:
    """Post-hoc diagnostic (user 2026-12-16, not part of any verdict): I4 after removing the lever-arm offset.

    The raw GT stores Velodyne x, the annotated GT camera Z. ``delta`` = median(ann[y + dy, x + dx] - raw[y, x])
    over the raw-valid pixels with an annotated value > 0 at ``ann_shift`` (as in ``alignment_stats``). The
    corrected raw map is raw + delta where raw > 0; V_raw is recomputed on it (lo < raw + delta < hi). I4_corr =
    AbsRel_scale(pred, ann on V_ann) / AbsRel_scale(pred, raw + delta on the corrected V_raw), each with its own
    oracle scale, exactly as I4 in ``i4_family``.
    """
    nan = float("nan")
    raw = np.asarray(raw, dtype=np.float64)
    ann = np.asarray(ann, dtype=np.float64)
    v_raw = base & (raw > lo) & (raw < hi)
    st = alignment_stats(raw, ann, v_raw, max(abs(int(ann_shift[0])), abs(int(ann_shift[1]))))
    delta = st[(int(ann_shift[0]), int(ann_shift[1]))]["med_diff"]
    out = {"delta": delta, "n_raw_corr": 0, "ars_raw_corr": nan, "I4_corr": nan}
    if not np.isfinite(delta):
        return out
    raw_c = np.where(raw > 0, raw + delta, 0.0)
    v_rc = base & (raw_c > lo) & (raw_c < hi)
    v_ann = base & (ann > lo) & (ann < hi)
    out["n_raw_corr"] = int(v_rc.sum())
    if out["n_raw_corr"] < min_pixels:
        return out
    out["ars_raw_corr"] = abs_rel_scale(pred[v_rc], raw_c[v_rc], lo, hi)[0]
    if int(v_ann.sum()) >= min_pixels:
        out["I4_corr"] = _ratio(abs_rel_scale(pred[v_ann], ann[v_ann], lo, hi)[0], out["ars_raw_corr"])
    return out


CODE_CLASSES = ("R", "G", "U")


def effective_class(primary: str, dominant: str) -> str:
    """Plan 3.4 / 3.5: R, G and U count as themselves; M counts as its dominant class (R or G). An M without
    a valid dominant class, or an unknown primary code, counts as U."""
    p, d = primary.strip().upper(), dominant.strip().upper()
    if p in CODE_CLASSES:
        return p
    if p == "M" and d in ("R", "G"):
        return d
    return "U"


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa for two raters over the same items (unweighted). NaN for no items; 1.0 when both raters
    use a single identical category (chance agreement 1)."""
    if len(a) != len(b):
        raise ValueError("raters must code the same items")
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((list(a).count(c) / n) * (list(b).count(c) / n) for c in cats)
    if pe >= 1.0:
        return 1.0
    return float((po - pe) / (1.0 - pe))

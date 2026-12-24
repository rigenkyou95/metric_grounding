"""Rows, error decomposition, sensitivity and gates of M0 (plan ``docs/m/m0_plan.md`` v2, Sections 3-6). Evaluation
side only: everything here is computed from stored label arrays and stored method profiles of the SAME sampled frames.

A method row = one un-dilated range profile per frame plus an optional set of rejected bins. Losses and areas use the
dilated profile, the path checks the un-dilated one (plan 3.1, 3.3).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from ..geometry.polar_profile import Sector, cleared_on_path, dilate, safe_range, sector_exit_m
from ..verify.m0_method import cell_inputs, cell_logit
from . import polar_eval as pe
from .m0_labels import CLEAN, NONE, SUSPECT
from .m0_probe import balanced_error

NAN = float("nan")
VARIANTS = ("primary", "suspect_true", "suspect_next", "h03")
CLASSES = ("occlusion", "plane", "radial", "missed", "support")


# ------------------------------------------------------------------------------------------- scenes

@dataclass
class Scene:
    """Scoreable frames of one pool scene; arrays (F, B). ``idx`` = rows of these frames in the stored profiles."""
    name: str
    idx: np.ndarray
    r: np.ndarray                    # r*, NaN without a clean obstacle
    st: np.ndarray
    ro: np.ndarray                   # r_obs
    w: np.ndarray                    # frame weights of L_seg
    front: np.ndarray
    lab: Dict[str, np.ndarray]       # numeric columns of labels_per_frame.csv
    P: Dict[str, np.ndarray]         # stored method arrays of these frames

    @property
    def scored(self) -> np.ndarray:
        return pe.scored_bins(self.st, self.ro)


def label_variant(L: Mapping[str, np.ndarray], variant: str):
    """``(status, r*, r_obs)`` of a label reading (plan 2.3): suspect bins not scored (primary, h03), taken as true
    obstacles (= every filter rule off), or replaced by the next clean return."""
    t = "_h03" if variant == "h03" else ""
    st, r1, rn = L["status" + t].copy(), L["r_first" + t], L["r_next" + t]
    sus = st == SUSPECT
    if variant == "suspect_true":
        st[sus] = CLEAN
    elif variant == "suspect_next":
        st[sus] = np.where(np.isfinite(rn[sus]), CLEAN, NONE)
        r1 = np.where(sus, rn, r1)
    elif variant not in VARIANTS:
        raise ValueError(variant)
    return st, np.where(st == CLEAN, r1, NAN), L["r_obs" + t]


def build_scene(name: str, L: Mapping[str, np.ndarray], rows: Sequence[Mapping[str, str]], P: Mapping[str, np.ndarray],
                pool: Mapping, variant: str = "primary") -> Optional[Scene]:
    """Scene of the pool, or None when it has too few scoreable or obstacle frames (plan 2.4)."""
    if list(L["frame"]) != [r["frame"] for r in rows] or list(P["frame"]) != list(L["frame"]):
        raise ValueError(f"{name}: labels and profiles hold different frames")
    st, r, ro = label_variant(L, variant)
    ok = (np.array([x["status"] == "ok" and x["plane_source"] == "lidar" for x in rows])
          & (pe.scored_bins(st, ro).mean(1) >= float(pool["min_scoreable_bin_share"])))
    if variant == "primary" and ok.tolist() != [x.get("scoreable") == "1" for x in rows]:
        raise ValueError(f"{name}: scoreable frames differ from the label run")
    obstacle = ok & (st == CLEAN).any(1)
    if ok.sum() < int(pool["min_scoreable_frames"]) or obstacle.sum() < int(pool["min_obstacle_frames"]):
        return None
    i = np.flatnonzero(ok)
    num = lambda x: float(x) if x not in ("", None) else NAN                                           # noqa: E731
    keys = [k for k in rows[i[0]] if k.startswith("s_") or k in ("kappa", "path_valid", "path_suspect", "overtop_hit",
                                                               "overtop_cells")]
    return Scene(name, i, r[i], st[i], ro[i], np.stack([pe.frame_weights(a, b) for a, b in zip(r[i], st[i])]),
                 L["front"][i], {k: np.array([num(rows[j][k]) for j in i]) for k in keys},
                 {k: np.asarray(v)[i] for k, v in P.items() if k not in ("frame", "fit_rows", "intr")})


# ------------------------------------------------------------------------------------------- rows

@dataclass
class Row:
    und: List[np.ndarray]                      # un-dilated profiles, one (F, B) array per scene
    dil: List[np.ndarray]
    reject: List[Optional[np.ndarray]]

    def bins(self, scenes: Sequence[Scene], sec: Sector) -> List[pe.SceneBins]:
        return [pe.SceneBins(s.name, pe.margins(d, s.r, s.st, sec), s.w, j)
                for s, d, j in zip(scenes, self.dil, self.reject)]


def make_row(scenes: Sequence[Scene], und: Sequence[np.ndarray], sec: Sector) -> Row:
    return Row(list(und), [np.stack([dilate(x, sec) for x in u]) for u in und], [None] * len(scenes))


def with_reject(scenes: Sequence[Scene], row: Row, score: Sequence[np.ndarray], frac: float) -> Row:
    """The row with floor(frac * N) of its N scored bins rejected by the uniform rule (plan 5.3)."""
    f, b, sc = (np.concatenate([np.nonzero(s.scored)[k] if k < 2 else np.full(int(s.scored.sum()), i)
                                for i, s in enumerate(scenes)]) for k in range(3))
    v = np.concatenate([x[s.scored] for x, s in zip(score, scenes)])
    names = np.array([s.name for s in scenes])[sc]
    R = pe.select_reject(v, names, f, b, frac)
    out = []
    for i, s in enumerate(scenes):
        m = np.zeros(s.st.shape, bool)
        m[f[sc == i], b[sc == i]] = R[sc == i]
        out.append(m)
    return Row(row.und, row.dil, out)


def scene_u(s: Scene, dil: np.ndarray, rej: Optional[np.ndarray], lam: float, sec: Sector) -> float:
    return float(np.nanmean(pe.u_area(pe.frame_areas(safe_range(dil, lam, sec, rej), s.r, s.st, s.ro, sec))))


def scene_metrics(s: Scene, und: np.ndarray, dil: np.ndarray, rej: Optional[np.ndarray], lam: float, sec: Sector,
                  path: Mapping, fan: Sequence[float]) -> Dict[str, float]:
    """All per-scene numbers of plan 3.3 / 3.4 at one lambda. Path losses are means over the frames whose path holds
    an obstacle (as L_seg, obstacle-free paths only enter the clear-road pass rates); L_fan takes that mean per arc first,
    then the mean over the arcs that meet an obstacle in this scene."""
    safe = safe_range(dil, lam, sec, rej)
    A = pe.frame_areas(safe, s.r, s.st, s.ro, sec)
    clean, viol = s.st == CLEAN, pe.margins(dil, s.r, s.st, sec) > lam
    viol &= True if rej is None else ~rej
    d = np.maximum(A["free_declared"] + A["wrong_occupied"] + A["wrong_occluded"], 1e-300)
    full = pe.ring(sec.r_min_m, sec.r_max_m, sec)
    hat = np.where(np.isfinite(und), und, np.inf)
    beyond = pe.ring(np.maximum(np.minimum(hat + sec.window_m, sec.r_max_m), safe), sec.r_max_m, sec)
    hold = pe.ring(safe, np.maximum(np.minimum(hat, sec.r_max_m), safe), sec)
    if rej is not None:
        beyond, hold = np.where(rej, 0.0, beyond), np.where(rej, full, hold)
    q = s.scored
    out = {"loss": float((s.w * viol).sum() / max(1, int((s.w.sum(1) > 0).sum()))),
           "u_area": float(np.nanmean(pe.u_area(A))), "l_area": float(pe.l_area(A).mean()),
           "l_area_occupied": float((A["wrong_occupied"] / d).mean()),
           "l_area_occluded": float((A["wrong_occluded"] / d).mean()), "l_ang": float(viol[clean].mean()),
           "undecided_behind": float((beyond * q).sum() / (full * q.sum())),
           "undecided_unsure": float((hold * q).sum() / (full * q.sum()))}
    bound = safe_range(und, lam, sec, rej)
    go = lambda f, k: cleared_on_path(bound[f], k, sec, float(path["method_half_m"]), float(path["step_m"]))  # noqa: E731
    hit, clear = [], defaultdict(list)
    for f in np.flatnonzero((s.lab["path_valid"] == 1) & (s.lab["path_suspect"] == 0)):
        k, t = float(s.lab["kappa"][f]), s.lab["s_path"][f]
        g = go(f, k)
        if math.isfinite(t):
            hit.append(g > t)
        else:
            for tau in path["clear_m"]:
                if min(sec.r_max_m, sector_exit_m(k, sec)) >= tau:
                    clear[tau].append(g >= tau)
    out["l_path"] = float(np.mean(hit)) if hit else NAN
    out |= {f"clear_{tau:g}m": float(np.mean(clear[tau])) if clear[tau] else NAN for tau in path["clear_m"]}
    T = {k: s.lab[f"s_fan_{k:+.2f}"] for k in fan}
    H = [np.mean([go(f, k) > t[f] for f in np.flatnonzero(np.isfinite(t))]) for k, t in T.items() if np.isfinite(t).any()]
    out["l_fan"] = float(np.mean(H)) if H else NAN                             # arcs weigh the same, however often they hit
    return out


def gain_intervals(scenes: Sequence[Scene], rows: Mapping[str, Row], lam: Mapping[str, float],
                   U: Mapping[str, np.ndarray], base: str, sec: Sector, alpha: float, step: float, n: int,
                   seed: int) -> Dict[str, Dict[str, float]]:
    """Gain in U_area over ``base`` per row. ``gain_u``: point estimate at the exact pool lambdas. ``_lo`` / ``_hi``:
    paired scene bootstrap that re-calibrates BOTH rows inside every resample. ``_fixed_*``: the same resamples with the
    pool lambdas kept, for reference only. ``lambda_*``: 95 % range of the re-calibrated lambda."""
    grid, c = pe.lambda_grid(sec, step, list(lam.values())), pe.scene_resamples(len(scenes), n, seed)

    def draw(r: Row):
        return pe.recalibrated(c, np.stack([pe.loss_curve(b, grid) for b in r.bins(scenes, sec)]),
                               np.stack([pe.usable_curve(d, j, s.r, s.st, s.ro, sec, grid)
                                         for s, d, j in zip(scenes, r.dil, r.reject)]), grid, alpha)

    q = lambda x: [float(v) for v in np.percentile(x, [2.5, 97.5])]                                    # noqa: E731
    u0, out = draw(rows[base])[1], {}
    for k, r in rows.items():
        l_, u = draw(r)
        d, e, f = U[k] - U[base], q(u - u0), q(l_)
        g = q(c @ d / len(scenes))
        out[k] = {"gain_u": float(d.mean()), "gain_u_lo": e[0], "gain_u_hi": e[1], "gain_u_fixed_lo": g[0],
                  "gain_u_fixed_hi": g[1], "lambda_lo": f[0], "lambda_hi": f[1]}
    return out


def crc_splits(n: int, k: int, splits: int, seed: int) -> List[np.ndarray]:
    """Calibration scene indices of every split; the same splits serve every row."""
    rng = np.random.default_rng(seed)
    return [np.sort(rng.permutation(n)[:k]) for _ in range(splits)]


def crc_row(scenes: Sequence[Scene], row: Row, splits: Sequence[np.ndarray], alpha: float,
            sec: Sector) -> Dict[str, np.ndarray]:
    """lambda, mean loss and mean U_area on the scenes outside the calibration set, per split. When no lambda meets the
    CRC bound, nothing is declared free (U = 0, loss = 0)."""
    B, out = row.bins(scenes, sec), {k: np.zeros(len(splits)) for k in ("lam", "loss", "u_area")}
    for i, cal in enumerate(splits):
        lam = pe.crc_lambda([B[j] for j in cal], alpha)
        out["lam"][i] = lam
        if math.isfinite(lam):
            te = np.setdiff1d(np.arange(len(scenes)), cal)
            out["loss"][i] = np.mean([B[j].loss(lam) for j in te])
            out["u_area"][i] = np.mean([scene_u(scenes[j], row.dil[j], row.reject[j], lam, sec) for j in te])
    return out


# ------------------------------------------------------------------------------------------- oracles, decomposition

def frame_scale(r_hat: np.ndarray, r_star: np.ndarray) -> np.ndarray:
    """``oracle_scale_frame``: per frame exp(-median log(r_hat / r*)) over the bins where both exist, 1 without any."""
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.log(r_hat / r_star)
    return np.array([math.exp(-np.median(a[np.isfinite(a)])) if np.isfinite(a).any() else 1.0 for a in x])


def segment_width(r: np.ndarray, st: np.ndarray) -> np.ndarray:
    """Number of bins of the obstacle segment each bin belongs to (0 = none), one frame."""
    g = pe.segments(r, st)
    return np.where(g >= 0, np.bincount(g[g >= 0], minlength=1)[np.maximum(g, 0)] if (g >= 0).any() else 0, 0)


def attribution(scenes: Sequence[Scene], row: Row, plane: Row, scale: Row, log_ratio: Sequence[np.ndarray], lam: float,
                sec: Sector, front_min: float) -> List[dict]:
    """One record per violating bin of ``row`` at ``lam`` (plan 5.2). ``weight`` = its share of the mean L_seg, so the
    class shares are segment-equal. The ``is_*`` columns are the non-exclusive tests."""
    out = []
    for i, s in enumerate(scenes):
        m, mp, ms = (pe.margins(x.dil[i], s.r, s.st, sec) for x in (row, plane, scale))
        F, n = pe.front_flags(s.front, front_min), int((s.w.sum(1) > 0).sum())
        width = np.stack([segment_width(a, b) for a, b in zip(s.r, s.st)])
        for f, b in np.argwhere((s.st == CLEAN) & (m > lam)):
            lr = float(log_ratio[i][f, b])
            seen = math.isfinite(lr)
            fix_p, fix_s = bool(mp[f, b] <= lam), bool(ms[f, b] <= lam)
            c = pe.violation_class(bool(F["front"][f, b]), fix_p, lr, seen)
            out.append({"scene": s.name, "frame": int(s.idx[f]), "bin": int(b), "r_star": float(s.r[f, b]),
                        "margin": float(m[f, b]), "log_ratio": lr, "segment_bins": int(width[f, b]),
                        "weight": float(s.w[f, b] / n / len(scenes)), "class": c,
                        "radial_kind": ("frame_scale" if fix_s else "local") if c == "radial" else "",
                        "front_undefined": int(F["undefined"][f, b]), "is_occlusion": int(F["front"][f, b]),
                        "is_plane": int(fix_p), "is_frame_scale": int(fix_s), "is_over_10pct": int(seen and lr > math.log(1.1)),
                        "is_over_50pct": int(not seen or lr > math.log(1.5))})
    return out


def class_shares(rec: Sequence[Mapping]) -> Dict[str, float]:
    """Segment-equal share of every class (sums to 1) and, for reference, the plain bin shares."""
    w = np.array([r["weight"] for r in rec], dtype=np.float64)
    c = np.array([r["class"] for r in rec])
    t = w.sum()
    return ({k: float(w[c == k].sum() / t) if t > 0 else NAN for k in CLASSES}
            | {f"bins_{k}": float((c == k).mean()) if len(c) else NAN for k in CLASSES})


def front_counts(scenes: Sequence[Scene], rec: Sequence[Mapping]) -> Dict[str, int]:
    """Bins whose occluder test is undefined (``front`` = NaN; treated as not occluded): among all clean bins of the
    pool and among the violating bins."""
    return {"clean_bins": int(sum((s.st == CLEAN).sum() for s in scenes)),
            "front_undefined_clean": int(sum((np.isnan(s.front) & (s.st == CLEAN)).sum() for s in scenes)),
            "violating_bins": len(rec), "front_undefined_violating": int(sum(r["front_undefined"] for r in rec))}


# ------------------------------------------------------------------------------------------- two kinds of unknown (G3)

def accurate_bins(s: Scene, tol: float) -> np.ndarray:
    """|log(r_road / r*)| <= tol, or no obstacle within r_max on both sides (plan 5.4, degeneration check)."""
    r = s.P["r_road"]
    with np.errstate(invalid="ignore", divide="ignore"):
        near = np.abs(np.log(r / s.r)) <= tol
    return np.where(s.st == CLEAN, np.isfinite(r) & near, ~np.isfinite(r))


def cell_errors(scenes: Sequence[Scene], row: Row, base: Mapping[str, Sequence[np.ndarray]], models: Mapping[str, Mapping],
                lam: float, sec: Sector, tol: float, cell_m: float) -> Dict[str, Dict[str, np.ndarray]]:
    """Balanced error per scene of the pure-geometry rule ("behind r_road + 1 m is occluded") and of the probes, over
    all cells and over the cells of accurate / inaccurate bins. NaN: one of the two classes is missing in the scene."""
    out = {g: defaultdict(list) for g in ("all", "accurate", "inaccurate")}
    for i, s in enumerate(scenes):
        c = pe.radial_cells(safe_range(row.dil[i], lam, sec), s.r, s.st, s.ro, sec, cell_m)
        k = (c["frame"], c["bin"])
        rr = s.P["r_road"][k]
        pred = {"geometry": c["r"] > rr + sec.window_m}
        pred |= {t: cell_logit(models[t], base[t][i][k], cell_inputs(c["r"], rr, sec)) > 0 for t in base}
        acc = accurate_bins(s, tol)[k]
        for g, m in (("all", np.ones(len(acc), bool)), ("accurate", acc), ("inaccurate", ~acc)):
            out[g]["cells"].append(int(m.sum()))
            for t, p in pred.items():
                out[g][t].append(balanced_error(c["occluded"][m], p[m]) if m.any() else NAN)
    return {g: {k: np.array(v, dtype=np.float64) for k, v in d.items()} for g, d in out.items()}


def relative_reduction(base: np.ndarray, new: np.ndarray, n: int, seed: int) -> List[float]:
    """[1 - mean(new) / mean(base), 2.5 %, 97.5 %], scenes resampled in pairs; NaN when the base error is 0."""
    ok = np.isfinite(base) & np.isfinite(new)
    a, b = base[ok], new[ok]
    if not len(a) or a.mean() <= 0:
        return [NAN, NAN, NAN]
    i = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    d = a[i].mean(1)
    x = 1.0 - np.divide(b[i].mean(1), d, out=np.ones(n), where=d > 0)
    return [float(1.0 - b.mean() / a.mean()), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


# ------------------------------------------------------------------------------------------- gates

def gates(S: Mapping[str, Mapping], T: Mapping[str, Mapping]) -> Dict[str, object]:
    """The five gates of plan 6, mechanically. ``S[rig]``: pool, v2_ok, gain_oracle, gain_T = [mean, lo, hi], T_vs_iic,
    T_vs_G, crc_gain_T, d_path, d_fan, visible_share, geo_error, cell_reduction_T = [x, lo, hi],
    cell_reduction_T_accurate, and ``drop`` = {gain_oracle, gain_T} without the suspicious scenes. ``T``: thresholds."""
    rigs = list(S)

    def g1(get: Callable) -> bool:
        x = [get(r)["gain_oracle"][0] for r in rigs]
        return sum(v >= T["g1"]["min_gain"] for v in x) >= T["min_rigs"] and all(v >= T["g1"]["third_gain"] for v in x)

    def g4_rig(d: Mapping) -> bool:
        g, o = d["gain_T"], d["gain_oracle"][0]
        return bool(g[0] >= T["g4"]["min_gain"] and g[0] >= T["g4"]["min_share"] * o and g[1] > 0)

    def g4(get: Callable) -> bool:
        return (sum(g4_rig(get(r)) for r in rigs) >= T["min_rigs"]
                and all(get(r)["gain_T"][0] >= T["g4"]["third_gain"] for r in rigs))

    main, drop = (lambda r: S[r]), (lambda r: S[r]["drop"])
    g3 = {r: bool(S[r]["geo_error"] >= T["g3"]["min_geometry_error"]
                  and S[r]["cell_reduction_T"][0] >= T["g3"]["min_reduction"]) for r in rigs}
    on = [r for r in rigs if g4_rig(S[r])]
    g5 = {r: bool(S[r]["T_vs_iic"] >= T["g5"]["over_iic"] and S[r]["T_vs_G"] >= T["g5"]["over_G"]
                  and S[r]["crc_gain_T"] > 0 and S[r]["d_path"] <= T["g5"]["max_path_rise"]
                  and S[r]["d_fan"] <= T["g5"]["max_path_rise"]) for r in on}
    v1 = all(S[r]["pool"] >= T["min_scenes"] for r in rigs)
    v2 = all(S[r]["v2_ok"] is True for r in rigs)
    out = {"V1_pool": v1, "V2_regression": v2, "G1": g1(main),
           "G2": sum(S[r]["visible_share"] >= T["g2"]["min_share"] for r in rigs) >= T["min_rigs"],
           "G3": sum(g3.values()) >= T["min_rigs"], "G4": g4(main), "G5": bool(on) and all(g5.values()),
           "G3_per_rig": g3, "G4_per_rig": {r: g4_rig(S[r]) for r in rigs}, "G5_per_rig": g5,
           "G1_without_suspicious": g1(drop), "G4_without_suspicious": g4(drop)}
    # plan 5.4: the accurate group shows "no gain" when the lower limit of the reduction is <= 0 (or undefined)
    out["two_unknowns_degenerate"] = {r: bool(g3[r] and not S[r]["cell_reduction_T_accurate"][1] > 0) for r in rigs}
    ok = all(out[k] for k in ("G1", "G2", "G3", "G4", "G5"))
    flip = ok and not (out["G1_without_suspicious"] and out["G4_without_suspicious"])
    out["flipped_by_suspicious_scenes"] = flip
    out["decision"] = "no_conclusion" if not (v1 and v2) else "pass" if ok and not flip else "stop"
    return out

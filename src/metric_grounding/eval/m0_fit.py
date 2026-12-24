"""Fitting of the leave-one-rig-out probe (plan ``docs/m/m0_plan.md`` v2, Section 5.4). Evaluation side: reads the
labels of the TRAINING rigs. The caller never loads the held-out rig, so nothing here can depend on it.

One table row = one scored bin of a fit frame (at most ``fit_frames_per_scene`` per pool scene). The 85 % part of the
scenes comes first, so that the fit and the selection part are contiguous slices of the memory-heavy token array.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ..geometry.polar_profile import Sector, safe_range
from ..verify import m0_method as mm
from . import m0_probe as mp
from . import polar_eval as pe
from .m0_rows import Row, Scene, make_row

GROUPS = ("G", "T")


def cap_per_bin(row: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Sorted indices of at most ``cap`` seeded random cells per table row."""
    p = np.random.default_rng(seed).permutation(len(row))
    p = p[np.argsort(row[p], kind="stable")]
    s = row[p]
    rank = np.arange(len(s)) - np.searchsorted(s, s, side="left")
    return np.sort(p[rank < cap])


def build_table(scenes: Mapping[str, Sequence[Scene]], fit_rows: Callable[[str, str], np.ndarray],
                strips: Callable[[str, str], np.ndarray], cfg: Mapping, sec: Sector, alpha: float, seed: int) -> dict:
    """Bins and cells of the training rigs. ``strips(rig, scene)`` = (n_fit, B, D) token strips of the sampled-frame
    rows ``fit_rows(rig, scene)``."""
    order, lam, split = [], {}, {}
    for rig in sorted(scenes):
        S = {s.name: s for s in scenes[rig]}
        a, b = mp.split_scenes(list(S), float(cfg["fit_share"]), seed)
        split[rig] = {"fit": a, "select": b}
        fs = [S[n] for n in a]
        lam[rig] = pe.pool_lambda(make_row(fs, [s.P["r_road"] for s in fs], sec).bins(fs, sec), alpha)
        order += [(0, rig, S[n]) for n in a] + [(1, rig, S[n]) for n in b]
    order.sort(key=lambda x: x[0])                                             # stable: fit part first
    plan, n = [], 0
    for part, rig, s in order:
        fr = fit_rows(rig, s.name)
        pos = {int(i): k for k, i in enumerate(s.idx)}
        k = np.array([j for j, i in enumerate(fr) if int(i) in pos], dtype=int)
        f = np.array([pos[int(fr[j])] for j in k], dtype=int)
        q = s.scored[f]
        plan.append((part, rig, s, k, f, q, n))
        n += int(q.sum())
    out, cells = {k: [] for k in ("G", "rig", "part", "r", "st", "ro")}, {k: [] for k in ("row", "r", "r_road", "occluded")}
    X = None
    for part, rig, s, k, f, q, at in plan:
        if not q.any():
            continue
        m = int(q.sum())
        out["G"].append(mm.geo_features({x: s.P[x][f] for x in ("r_road", "conf", "grad", "h_ratio", "f1_valid")}, sec)[q])
        out["rig"].append(np.full(m, rig))
        out["part"].append(np.full(m, part))
        for key, v in (("r", s.r), ("st", s.st), ("ro", s.ro)):
            out[key].append(v[f][q])
        t = strips(rig, s.name)
        if X is None:
            X = np.empty((n, t.shape[2]), dtype=np.float16)
        X[at:at + m] = np.asarray(t[k])[q]
        und = s.P["r_road"][f]
        dil = make_row([s], [und], sec).dil[0]
        c = pe.radial_cells(safe_range(dil, lam[rig], sec), s.r[f], s.st[f], s.ro[f], sec, float(cfg["cell_m"]))
        num = np.full(q.shape, -1)
        num[q] = at + np.arange(m)
        cells["row"].append(num[c["frame"], c["bin"]])
        cells["r"].append(c["r"])
        cells["r_road"].append(und[c["frame"], c["bin"]])
        cells["occluded"].append(c["occluded"])
    T = {k: np.concatenate(v) for k, v in out.items()}
    C = {k: np.concatenate(v) for k, v in cells.items()}
    i = cap_per_bin(C["row"], int(cfg["cells_per_bin"]), seed)
    return {**T, "X": X, "cells": {k: v[i] for k, v in C.items()}, "lam": lam, "split": split,
            "n_fit": int((T["part"] == 0).sum())}


def fit_group(D: Mapping, group: str, cfg: Mapping, sec: Sector) -> Tuple[Dict[str, np.ndarray], List[dict]]:
    """Transform, eight first-hit models and the cell model of one feature group; model arrays and a fit summary."""
    a, Cs = D["n_fit"], [float(x) for x in cfg["C"]]
    G, X = D["G"], (D["X"] if group == "T" else None)
    tr = mp.fit_transform(G[:a], None if X is None else X[:a], mp.rig_weights(D["rig"][:a]), int(cfg["pca_dim"]))
    Z = tr.apply(G, X)
    y, use = pe.first_hit_targets(D["r"], D["st"], D["ro"], sec, int(cfg["log_segments"]))
    fit, hit, info = np.arange(len(G)) < a, [], []

    def run(Z_, y_, rig_, fit_, balanced, name):
        w = [mp.rig_weights(rig_[m], y_[m] if balanced else None) for m in (fit_, ~fit_)]
        m = mp.fit_probe(Z_[fit_], y_[fit_], w[0], Z_[~fit_], y_[~fit_], w[1], Cs)
        info.append({"group": group, "model": name, "C": m["C"], "select_log_loss": m["loss"], "n_fit": int(fit_.sum()),
                     "n_select": int((~fit_).sum()), "positives_fit": int(y_[fit_].sum())})
        return m

    for j in range(y.shape[1]):
        u = use[:, j]
        hit.append(run(Z[u], y[u, j].astype(int), D["rig"][u], fit[u], False, f"first_hit_{j}"))
    c = D["cells"]
    E, cf, yc = mm.cell_inputs(c["r"], c["r_road"], sec), fit[c["row"]], c["occluded"].astype(int)
    w = mp.rig_weights(D["rig"][c["row"]][cf])
    mean = np.average(E[cf], axis=0, weights=w)
    std = np.sqrt(np.average((E[cf] - mean) ** 2, axis=0, weights=w))
    std = np.where(std > 1e-9, std, 1.0)
    cell = run(np.concatenate([Z[c["row"]], (E - mean) / std], 1), yc, D["rig"][c["row"]], cf, True, "cell")
    return mm.pack_model(tr, hit, cell, mean, std), info

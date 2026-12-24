"""Method side of M0 (plan ``docs/m/m0_plan.md`` v2, Sections 4 and 5.4): FM polar profiles, probe features and probe
scoring. No ground truth is used here and nothing of ``metric_grounding.eval`` is imported; the two entry points that
use it on real frames run under the GT guard.

Input of a frame: cached FM depth / confidence on the crop grid, crop intrinsics and the F1 road plane row of the
alpha'-0 features run (plane, h_cal, f1_valid).
"""

from __future__ import annotations

import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import numpy as np

from ..geometry import polar_profile as pp
from . import x0_corridor as xc

CONF_MAX = 65504.0                                       # largest finite fp16 value (cached confidences may overflow)
GEO_FEATURES = ("log_r", "log_r_left", "log_r_right", "empty", "empty_left", "empty_right", "log_conf", "grad_log_z",
                "log_h_ratio", "f1_valid")
BIN_KEYS = ("r_road", "r_raw", "r_road_h03", "n_road", "conf", "grad")


# ------------------------------------------------------------------------------------------- cached inputs

def sample_frames(n: int, cap: int) -> List[int]:
    """At most ``cap`` evenly spaced indices of 0..n-1 (same rule as the label side, checked by a test)."""
    return list(range(n)) if n <= cap else np.unique(np.round(np.linspace(0, n - 1, cap)).astype(int)).tolist()


def npz_member(path: Path, name: str) -> np.ndarray:
    """Read-only memory map of one array of an UNCOMPRESSED npz file."""
    with zipfile.ZipFile(path) as z:
        zi = z.getinfo(name + ".npy")
    if zi.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{path}: {name} is compressed")
    with open(path, "rb") as f:
        f.seek(zi.header_offset)
        a, b = struct.unpack("<HH", f.read(30)[26:30])
        f.seek(a + b, 1)
        read = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        shape, fortran, dtype = read[np.lib.format.read_magic(f)](f)
        off = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=off, shape=shape, order="F" if fortran else "C")


def open_maps(path: Path) -> Dict[str, np.ndarray]:
    """Cached maps of one scene: depth and confidence as memory maps, the small arrays in memory."""
    with np.load(path) as z:
        out = {"intr_in": z["intr_in"], "geo": z["geo"], "frame": [str(x) for x in z["frame"]]}
    return out | {"depth_z": npz_member(path, "depth_z"), "conf": npz_member(path, "conf")}


def plane_row(row: Mapping[str, str]) -> Dict[str, object]:
    """F1 plane of one ``features_per_frame.csv`` row (the calibration plane when f1_valid = 0)."""
    return {"n": np.array([float(row[k]) for k in ("plane_nx", "plane_ny", "plane_nz")]), "c": float(row["plane_c"]),
            "h_cal": float(row["h_cal"]), "valid": bool(int(row["f1_valid"]))}


def intr_dict(v) -> Dict[str, float]:
    return dict(zip(("fx", "fy", "cx", "cy"), (float(x) for x in v)))


# ------------------------------------------------------------------------------------------- profiles

def log_gradient(depth: np.ndarray) -> np.ndarray:
    """Gradient magnitude of log depth per crop pixel (central differences); NaN next to invalid pixels."""
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.gradient(np.log(np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float64)))
    return np.hypot(*g)


def frame_bins(depth: np.ndarray, conf: np.ndarray, intr: Mapping[str, float], plane: Mapping[str, object],
               sec: pp.Sector, sec_lo: pp.Sector, sup: pp.PixelSupport) -> Dict[str, object]:
    """Per-bin method quantities of one frame (plan 4): r_road (scaled, row (ii)), r_raw (unscaled, row (i)),
    r_road_h03 (height limit of the sensitivity row), n_road, and the median confidence and log-depth gradient of the
    supporting pixels (of all pixels of the bin when nothing is detected), plus h_ratio and f1_valid."""
    depth = np.asarray(depth, dtype=np.float32)
    X, rows, cols = xc.backproject(depth, intr)
    k, n, c = pp.scaled_plane(plane["n"], plane["c"], plane["h_cal"], plane["valid"], plane["n"], plane["c"])
    f = (intr["fx"], intr["fy"])
    Xs = X * k
    h = xc.heights_above_plane(Xs, n, c)
    r_road, n_road, mem = pp.profile_from_points(Xs, rows, h, *f, sec, sup)
    out = {"r_road": r_road, "n_road": n_road, "h_ratio": k, "f1_valid": int(plane["valid"]),
           "r_road_h03": pp.profile_from_points(Xs, rows, h, *f, sec_lo, sup)[0],
           "r_raw": pp.profile_from_points(X, rows, xc.heights_above_plane(X, plane["n"], plane["c"]), *f, sec, sup)[0]}
    b = pp.bin_index(pp.polar(X)[0], sec)
    q = {"conf": np.minimum(np.asarray(conf)[rows, cols].astype(np.float64), CONF_MAX),
         "grad": log_gradient(depth)[rows, cols]}
    out |= {key: np.full(sec.n_bins, np.nan) for key in q}
    for i in range(sec.n_bins):
        s = np.flatnonzero(mem == i) if n_road[i] else np.flatnonzero(b == i)
        for key, v in q.items():
            w = v[s][np.isfinite(v[s])]
            if w.size:
                out[key][i] = np.median(w)
    return out


def geo_features(P: Mapping[str, np.ndarray], sec: pp.Sector) -> np.ndarray:
    """Group G of the probe, (F, B) arrays -> (F, B, 10), columns ``GEO_FEATURES``. An empty bin has log r = log r_max;
    the outer neighbour of an edge bin is the bin itself."""
    r = np.asarray(P["r_road"], dtype=np.float64)
    e = ~np.isfinite(r)
    lr = np.log(np.where(e, sec.r_max_m, r))
    left = lambda a: np.concatenate([a[:, :1], a[:, :-1]], 1)                                          # noqa: E731
    right = lambda a: np.concatenate([a[:, 1:], a[:, -1:]], 1)                                         # noqa: E731
    fr = lambda k: np.broadcast_to(np.asarray(P[k], dtype=np.float64)[:, None], r.shape)               # noqa: E731
    out = np.stack([lr, left(lr), right(lr), e, left(e), right(e), np.log(P["conf"]), P["grad"], np.log(fr("h_ratio")),
                    fr("f1_valid")], -1).astype(np.float64)
    if not np.isfinite(out).all():
        raise ValueError("non-finite geometry feature")
    return out


# ------------------------------------------------------------------------------------------- tokens

def token_columns(theta_edges_deg: np.ndarray, fx: float, cx: float, n_cols: int, patch: int = 14) -> np.ndarray:
    """(bins, n_cols) weights: overlap of the image strip of each angle bin with every token column, rows summing to 1
    (zero when the strip is outside the image). X / Z = (u - cx) / fx, so the strip does not depend on the row."""
    u = cx + fx * np.tan(np.radians(np.asarray(theta_edges_deg, dtype=np.float64))) + 0.5       # pixel-edge units
    lo, hi = np.arange(n_cols) * patch, (np.arange(n_cols) + 1) * patch
    w = np.clip(np.minimum(u[1:, None], hi) - np.maximum(u[:-1, None], lo), 0.0, None)
    s = w.sum(axis=1, keepdims=True)
    return np.divide(w, s, out=np.zeros_like(w), where=s > 0)


def token_strips(tokens: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(rows, cols, C) tokens -> (bins, 3 C): upper / middle / lower third of the rows, averaged, concatenated."""
    t = np.asarray(tokens, dtype=np.float32)
    return np.concatenate([weights.astype(np.float32) @ part.mean(axis=0) for part in np.array_split(t, 3, axis=0)], 1)


def frame_strips(tokens: np.ndarray, intr: Mapping[str, float], sec: pp.Sector, patch: int) -> np.ndarray:
    """Token strips (B, 3 C) of one frame in fp16; the same function serves fitting and scoring."""
    e = -sec.half_deg + sec.bin_deg * np.arange(sec.n_bins + 1)
    return token_strips(tokens, token_columns(e, intr["fx"], intr["cx"], tokens.shape[1], patch)).astype(np.float16)


# ------------------------------------------------------------------------------------------- probe, application only

@dataclass
class Transform:
    """Fixed standardisation (and token PCA) of the probe; fitted by ``eval/m0_probe.fit_transform``."""
    mean: np.ndarray
    std: np.ndarray
    n_geo: int
    pca_mean: Optional[np.ndarray] = None
    basis: Optional[np.ndarray] = None

    def raw(self, G: np.ndarray, T: Optional[np.ndarray], block: int = 8192) -> np.ndarray:
        G = np.asarray(G, dtype=np.float64)
        if self.basis is None:
            return G
        out = np.empty((len(G), G.shape[1] + self.basis.shape[1]))
        out[:, :G.shape[1]] = G
        for i in range(0, len(G), block):
            out[i:i + block, G.shape[1]:] = (np.asarray(T[i:i + block], dtype=np.float64) - self.pca_mean) @ self.basis
        return out

    def apply(self, G: np.ndarray, T: Optional[np.ndarray] = None) -> np.ndarray:
        return (self.raw(G, T) - self.mean) / self.std


def predict(model: Mapping[str, object], Z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(np.asarray(Z) @ model["coef"] + model["intercept"])))


def pack_model(tr: Transform, hit: List[Mapping], cell: Mapping, cell_mean: np.ndarray, cell_std: np.ndarray) -> dict:
    """Arrays of one feature group for ``np.savez``."""
    d = {"mean": tr.mean, "std": tr.std, "n_geo": np.array(tr.n_geo), "hit_coef": np.stack([m["coef"] for m in hit]),
         "hit_intercept": np.array([m["intercept"] for m in hit]), "cell_coef": cell["coef"],
         "cell_intercept": np.array(cell["intercept"]), "cell_mean": cell_mean, "cell_std": cell_std}
    return d | ({"pca_mean": tr.pca_mean, "basis": tr.basis} if tr.basis is not None else {})


def score_bins(model: Mapping[str, np.ndarray], G: np.ndarray, T: Optional[np.ndarray]) -> Dict[str, np.ndarray]:
    """Per bin: first-hit probabilities ``p`` (N, 8) and ``cell_base``, the part of the cell logit that does not depend
    on the cell (see :func:`cell_logit`)."""
    tr = Transform(model["mean"], model["std"], int(model["n_geo"]), model.get("pca_mean"), model.get("basis"))
    Z = tr.apply(G, T)
    return {"p": 1.0 / (1.0 + np.exp(-(Z @ model["hit_coef"].T + model["hit_intercept"]))),
            "cell_base": Z @ model["cell_coef"][:-2] + float(model["cell_intercept"])}


def cell_inputs(r_cell: np.ndarray, r_road: np.ndarray, sec: pp.Sector) -> np.ndarray:
    """The two inputs of a radial cell (plan 5.4): its range and range / r_road (r_max when nothing is detected)."""
    return np.stack([r_cell, r_cell / np.where(np.isfinite(r_road), r_road, sec.r_max_m)], -1)


def cell_logit(model: Mapping[str, np.ndarray], base: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    return base + ((inputs - model["cell_mean"]) / model["cell_std"]) @ model["cell_coef"][-2:]

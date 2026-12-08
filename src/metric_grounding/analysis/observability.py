"""Observability of Blueprint A's measurement model: Jacobian rank and Fisher information
(plan Section 2, statements P1-P8; experiment E-A0).

Parameters (all optional, chosen per problem by name):

    a, b          DA V2 affine parameters of frame t-1 (raw = a / Z + b)
    phi, psi, H   road plane of frame t-1 (geometry/plane.py)
    w0, w1, w2    rotation perturbation, R = exp([w]x) R_true (left; derivatives at w = 0)
    Tx, Ty, Tz    metric translation, X_t = R X_{t-1} + T
    a1, b1        DA V2 affine parameters of frame t
    rho_j         inverse depth of static (non-road) point j in frame t-1 (nuisance)

Measurement blocks (all noise i.i.d. Gaussian unless the caller subsamples):

    road_raw      raw_{t-1} at road pixel i:   a g^T r_i + b,               sigma_raw
    road_flow     flow end point of road pixel: pi(R r_i + T g^T r_i),       sigma_flow
    static_flow   flow end point of static j:   pi(R r_j / rho_j + T),       sigma_flow
    static_raw0   raw_{t-1} at static j:        a rho_j + b,                 sigma_raw
    static_raw1   raw_t at static j:            a1 / Z_t(j) + b1,            sigma_raw

with ``g = n(phi, psi) / H``. Every block has an analytic Jacobian; ``numeric_jacobian``
gives central finite differences of the same predictions for the tests.

Fixing a parameter (``known=...``) removes its column. Rank uses an SVD with a relative
tolerance on column-normalized Jacobians, so that parameters of different units compare.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from metric_grounding.geometry.homography import skew, so3_exp
from metric_grounding.geometry.plane import normal_from_pitch_roll, normal_jacobian

GLOBAL_PARAMS = ("a", "b", "phi", "psi", "H", "w0", "w1", "w2", "Tx", "Ty", "Tz", "a1", "b1")
BLOCKS = ("road_raw", "road_flow", "static_flow", "static_raw0", "static_raw1")


@dataclass
class Scene:
    """Synthetic two-frame scene in normalized coordinates (rays with z = 1)."""
    road_rays: np.ndarray                    # (N, 3) frame t-1
    truth: Dict[str, float]                  # a, b, phi, psi, H, a1, b1
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    T: np.ndarray = field(default_factory=lambda: np.zeros(3))
    static_rays: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    static_rho: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def theta(self) -> Dict[str, float]:
        th = {k: float(self.truth.get(k, 0.0)) for k in ("a", "b", "phi", "psi", "H",
                                                          "a1", "b1")}
        th.update({"w0": 0.0, "w1": 0.0, "w2": 0.0,
                   "Tx": float(self.T[0]), "Ty": float(self.T[1]), "Tz": float(self.T[2])})
        for j, rho in enumerate(self.static_rho):
            th[f"rho_{j}"] = float(rho)
        return th


def param_names(scene: Scene, blocks: Sequence[str]) -> List[str]:
    """Parameters that the given blocks depend on, in canonical order."""
    used = set()
    if "road_raw" in blocks:
        used |= {"a", "b", "phi", "psi", "H"}
    if "road_flow" in blocks:
        used |= {"phi", "psi", "H", "w0", "w1", "w2", "Tx", "Ty", "Tz"}
    if "static_flow" in blocks:
        used |= {"w0", "w1", "w2", "Tx", "Ty", "Tz"}
    if "static_raw0" in blocks:
        used |= {"a", "b"}
    if "static_raw1" in blocks:
        used |= {"w0", "w1", "w2", "Tx", "Ty", "Tz", "a1", "b1"}
    names = [p for p in GLOBAL_PARAMS if p in used]
    if any(b in blocks for b in ("static_flow", "static_raw0", "static_raw1")):
        names += [f"rho_{j}" for j in range(len(scene.static_rho))]
    return names


def _unpack(th: Dict[str, float], scene: Scene):
    w = np.array([th["w0"], th["w1"], th["w2"]])
    R = so3_exp(w) @ scene.R
    T = np.array([th["Tx"], th["Ty"], th["Tz"]])
    n = normal_from_pitch_roll(th["phi"], th["psi"])
    rho = np.array([th[f"rho_{j}"] for j in range(len(scene.static_rho))])
    return R, T, n, rho


def predict(scene: Scene, th: Dict[str, float], blocks: Sequence[str]) -> np.ndarray:
    """Stacked noise-free predictions of the blocks (order of ``blocks``)."""
    R, T, n, rho = _unpack(th, scene)
    H = th["H"]
    out = []
    r = scene.road_rays
    s = scene.static_rays
    for blk in blocks:
        if blk == "road_raw":
            out.append(th["a"] * (r @ n) / H + th["b"])
        elif blk == "road_flow":
            p = r @ R.T + np.outer((r @ n) / H, T)
            out.append((p[:, :2] / p[:, 2:3]).reshape(-1))
        elif blk == "static_flow":
            p = (s / rho[:, None]) @ R.T + T
            out.append((p[:, :2] / p[:, 2:3]).reshape(-1))
        elif blk == "static_raw0":
            out.append(th["a"] * rho + th["b"])
        elif blk == "static_raw1":
            p = (s / rho[:, None]) @ R.T + T
            out.append(th["a1"] / p[:, 2] + th["b1"])
        else:
            raise ValueError(f"unknown block {blk}")
    return np.concatenate(out) if out else np.zeros(0)


def _dpi(p: np.ndarray) -> np.ndarray:
    """d pi(p) / d p, (N, 2, 3)."""
    N = p.shape[0]
    pz = p[:, 2]
    d = np.zeros((N, 2, 3))
    d[:, 0, 0] = 1 / pz
    d[:, 1, 1] = 1 / pz
    d[:, 0, 2] = -p[:, 0] / pz ** 2
    d[:, 1, 2] = -p[:, 1] / pz ** 2
    return d


def jacobian(scene: Scene, th: Dict[str, float], blocks: Sequence[str],
             names: Sequence[str]) -> np.ndarray:
    """Analytic Jacobian of :func:`predict` w.r.t. ``names`` (rotation part exact at w = 0)."""
    R, T, n, rho = _unpack(th, scene)
    H = th["H"]
    dn = normal_jacobian(th["phi"], th["psi"])        # (3, 2)
    col = {p: i for i, p in enumerate(names)}
    rows = []
    r = scene.road_rays
    s = scene.static_rays
    M = len(rho)

    def put(J, name, values):
        if name in col:
            J[:, col[name]] = values

    for blk in blocks:
        if blk == "road_raw":
            J = np.zeros((r.shape[0], len(names)))
            rn = r @ n
            put(J, "a", rn / H)
            put(J, "b", 1.0)
            put(J, "phi", th["a"] * (r @ dn[:, 0]) / H)
            put(J, "psi", th["a"] * (r @ dn[:, 1]) / H)
            put(J, "H", -th["a"] * rn / H ** 2)
            rows.append(J)
        elif blk == "road_flow":
            N = r.shape[0]
            rn = r @ n
            Rr = r @ R.T
            p = Rr + np.outer(rn / H, T)
            dp = {}
            Sx = np.array([skew(v) for v in Rr]).reshape(-1, 3, 3)
            for k in range(3):
                dp[f"w{k}"] = -Sx[:, :, k]
                e = np.zeros(3)
                e[k] = 1.0
                dp["T" + "xyz"[k]] = np.outer(rn / H, e)
            dp["phi"] = np.outer((r @ dn[:, 0]) / H, T)
            dp["psi"] = np.outer((r @ dn[:, 1]) / H, T)
            dp["H"] = np.outer(-rn / H ** 2, T)
            d = _dpi(p)
            J = np.zeros((2 * N, len(names)))
            for name, v in dp.items():
                if name in col:
                    J[:, col[name]] = np.einsum("nij,nj->ni", d, v).reshape(-1)
            rows.append(J)
        elif blk in ("static_flow", "static_raw1"):
            X = s / rho[:, None]
            RX = X @ R.T
            p = RX + T
            Sx = np.array([skew(v) for v in RX]).reshape(-1, 3, 3)
            dp = {}
            for k in range(3):
                dp[f"w{k}"] = -Sx[:, :, k]
                e = np.zeros(3)
                e[k] = 1.0
                dp["T" + "xyz"[k]] = np.tile(e, (M, 1))
            dp_drho = -(s @ R.T) / rho[:, None] ** 2           # (M, 3), point j only
            if blk == "static_flow":
                d = _dpi(p)
                J = np.zeros((2 * M, len(names)))
                for name, v in dp.items():
                    if name in col:
                        J[:, col[name]] = np.einsum("nij,nj->ni", d, v).reshape(-1)
                dr = np.einsum("nij,nj->ni", d, dp_drho)       # (M, 2)
                for j in range(M):
                    if f"rho_{j}" in col:
                        J[2 * j:2 * j + 2, col[f"rho_{j}"]] = dr[j]
            else:
                pz = p[:, 2]
                g = -th["a1"] / pz ** 2                          # d raw1 / d p_z
                J = np.zeros((M, len(names)))
                for name, v in dp.items():
                    if name in col:
                        J[:, col[name]] = g * v[:, 2]
                put(J, "a1", 1.0 / pz)
                put(J, "b1", 1.0)
                for j in range(M):
                    if f"rho_{j}" in col:
                        J[j, col[f"rho_{j}"]] = g[j] * dp_drho[j, 2]
            rows.append(J)
        elif blk == "static_raw0":
            J = np.zeros((M, len(names)))
            put(J, "a", rho)
            put(J, "b", 1.0)
            for j in range(M):
                if f"rho_{j}" in col:
                    J[j, col[f"rho_{j}"]] = th["a"]
            rows.append(J)
        else:
            raise ValueError(f"unknown block {blk}")
    return np.vstack(rows) if rows else np.zeros((0, len(names)))


def numeric_jacobian(scene: Scene, th: Dict[str, float], blocks: Sequence[str],
                     names: Sequence[str], rel_step: float = 1e-6) -> np.ndarray:
    """Central finite differences of :func:`predict`."""
    cols = []
    for p in names:
        h = rel_step * max(1.0, abs(th[p]))
        tp, tm = dict(th), dict(th)
        tp[p] += h
        tm[p] -= h
        cols.append((predict(scene, tp, blocks) - predict(scene, tm, blocks)) / (2 * h))
    return np.stack(cols, axis=1)


def noise_vector(scene: Scene, blocks: Sequence[str], sigma_raw: float,
                 sigma_flow: float) -> np.ndarray:
    """Per-row noise standard deviations matching :func:`predict`."""
    out = []
    N, M = scene.road_rays.shape[0], len(scene.static_rho)
    for blk in blocks:
        if blk == "road_raw":
            out.append(np.full(N, sigma_raw))
        elif blk == "road_flow":
            out.append(np.full(2 * N, sigma_flow))
        elif blk == "static_flow":
            out.append(np.full(2 * M, sigma_flow))
        elif blk in ("static_raw0", "static_raw1"):
            out.append(np.full(M, sigma_raw))
    return np.concatenate(out)


@dataclass
class RankResult:
    names: List[str]
    rank: int
    singular_values: np.ndarray
    null_space: np.ndarray        # (n_params, k) in the *unscaled* parameter coordinates


def jacobian_rank(J: np.ndarray, names: Sequence[str], rel_tol: float = 1e-8) -> RankResult:
    """Numerical rank of ``J`` after scaling every column to unit norm."""
    scale = np.linalg.norm(J, axis=0)
    scale[scale == 0] = 1.0
    Js = J / scale
    _, sv, Vt = np.linalg.svd(Js, full_matrices=True)
    tol = rel_tol * (sv[0] if sv.size else 0.0)
    rank = int(np.sum(sv > tol))
    null = Vt[rank:].T / scale[:, None]
    if null.size:
        null = null / np.linalg.norm(null, axis=0)
    return RankResult(names=list(names), rank=rank, singular_values=sv, null_space=null)


def fisher(J: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    Jw = J / sigmas[:, None]
    return Jw.T @ Jw


def marginal_std(F: np.ndarray, names: Sequence[str],
                 wanted: Iterable[str]) -> Dict[str, float]:
    """Cramer-Rao standard deviations of ``wanted`` (inf if F is singular in that direction)."""
    names = list(names)
    try:
        cond = np.linalg.cond(F)
        if not np.isfinite(cond) or cond > 1e15:
            raise np.linalg.LinAlgError
        C = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        return {w: float("inf") for w in wanted}
    return {w: float(np.sqrt(max(C[names.index(w), names.index(w)], 0.0))) for w in wanted}


def analyze(scene: Scene, blocks: Sequence[str], known: Iterable[str] = (),
            sigma_raw: Optional[float] = None, sigma_flow: Optional[float] = None,
            wanted: Iterable[str] = ("b", "phi")) -> Dict[str, object]:
    """Rank (and, with noise levels, Cramer-Rao stds) of one measurement configuration."""
    known = set(known)
    names = [p for p in param_names(scene, blocks) if p not in known]
    th = scene.theta()
    J = jacobian(scene, th, blocks, names)
    rr = jacobian_rank(J, names)
    out: Dict[str, object] = {"blocks": list(blocks), "known": sorted(known),
                              "n_params": len(names), "rank": rr.rank, "names": names,
                              "null_space": rr.null_space}
    if sigma_raw is not None and sigma_flow is not None:
        F = fisher(J, noise_vector(scene, blocks, sigma_raw, sigma_flow))
        out["std"] = marginal_std(F, names, [w for w in wanted if w in names])
    return out


def null_direction_scale(scene: Scene, names: Sequence[str]) -> np.ndarray:
    """P2 null direction: d/dk of (a, H, T, a1) -> k(a, H, T, a1), rho -> rho / k at k = 1."""
    th = scene.theta()
    v = np.zeros(len(names))
    for i, p in enumerate(names):
        if p in ("a", "H", "Tx", "Ty", "Tz", "a1"):
            v[i] = th[p]
        elif p.startswith("rho_"):
            v[i] = -th[p]
    nv = np.linalg.norm(v)
    return v / nv if nv > 0 else v


def null_direction_pitch_shift(scene: Scene, names: Sequence[str]) -> np.ndarray:
    """P1 null direction of the road term alone, at zero roll: moving phi changes
    ``c_0 = a sin(phi) / H + b`` and ``c_y = a cos(phi) / H``; keeping c fixed needs
    ``d b = -a cos(phi) / H d phi + ...`` together with ``d a`` such that
    ``a cos(phi)`` is constant: ``d a = a tan(phi) d phi``.
    """
    th = scene.theta()
    a, phi, H = th["a"], th["phi"], th["H"]
    v = np.zeros(len(names))
    da = a * np.tan(phi)
    db = -(da * np.sin(phi) + a * np.cos(phi)) / H
    for i, p in enumerate(names):
        if p == "phi":
            v[i] = 1.0
        elif p == "a":
            v[i] = da
        elif p == "b":
            v[i] = db
    return v / np.linalg.norm(v)


def in_span(v: np.ndarray, basis: np.ndarray, tol: float = 1e-6) -> bool:
    """True if unit vector ``v`` lies in the column span of ``basis``."""
    if basis.size == 0:
        return False
    Q, _ = np.linalg.qr(basis)
    resid = v - Q @ (Q.T @ v)
    return float(np.linalg.norm(resid)) < tol


# --------------------------------------------------------------------------- correlated noise
def matern32(d: np.ndarray) -> np.ndarray:
    """Matern-3/2 correlation of a scaled distance ``d`` (unit length scale)."""
    x = np.sqrt(3.0) * d
    return (1.0 + x) * np.exp(-x)


def fit_matern32_length(lags: np.ndarray, corr: np.ndarray, min_corr: float = 0.2) -> float:
    """Least-squares length scale of ``matern32(lag / ell)`` on the lags before the empirical
    correlation first falls below ``min_corr``. NaN if fewer than 3 such lags."""
    lags = np.asarray(lags, dtype=np.float64)
    corr = np.asarray(corr, dtype=np.float64)
    below = np.nonzero(~(corr >= min_corr))[0]
    stop = int(below[0]) if below.size else len(lags)
    if stop < 3:
        return float("nan")
    lg, cr = lags[:stop], corr[:stop]
    grid = np.exp(np.linspace(np.log(1.0), np.log(5000.0), 2000))
    sse = [float(np.sum((matern32(lg / ell) - cr) ** 2)) for ell in grid]
    i = int(np.argmin(sse))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    fine = np.linspace(lo, hi, 400)
    sse = [float(np.sum((matern32(lg / ell) - cr) ** 2)) for ell in fine]
    return float(fine[int(np.argmin(sse))])


def row_pixels(scene: Scene, blocks: Sequence[str], fx: float, fy: float, cx: float,
               cy: float) -> Tuple[np.ndarray, np.ndarray]:
    """Pixel position (frame t-1) and noise group of every row of :func:`predict`.

    Groups: one per (block, flow component); rows of different groups are independent.
    """
    pix, grp = [], []
    gid = 0

    def px(rays):
        return np.column_stack([fx * rays[:, 0] + cx, fy * rays[:, 1] + cy])

    for blk in blocks:
        rays = scene.road_rays if blk.startswith("road") else scene.static_rays
        p = px(rays)
        if blk in ("road_flow", "static_flow"):
            P = np.repeat(p, 2, axis=0)
            g = np.tile([gid, gid + 1], len(p))
            gid += 2
        else:
            P = p
            g = np.full(len(p), gid)
            gid += 1
        pix.append(P)
        grp.append(g)
    return np.vstack(pix), np.concatenate(grp)


def fisher_correlated(J: np.ndarray, sigmas: np.ndarray, pixels: np.ndarray,
                      groups: np.ndarray, ell: Dict[int, Optional[Tuple[float, float]]],
                      jitter: float = 1e-9) -> np.ndarray:
    """Fisher information ``J^T Sigma^-1 J`` with block-diagonal Sigma.

    Within group k, ``Sigma_ij = s_i s_j matern32(sqrt((du/ell_u)^2 + (dv/ell_v)^2))`` with
    ``ell[k] = (ell_u, ell_v)``; ``ell[k] = None`` means independent rows. ``jitter`` (relative)
    is added to the diagonal for numerical stability.
    """
    from scipy.linalg import cho_factor, cho_solve
    F = np.zeros((J.shape[1], J.shape[1]))
    for k in np.unique(groups):
        idx = np.nonzero(groups == k)[0]
        Jk, sk = J[idx], sigmas[idx]
        lk = ell.get(int(k))
        if lk is None:
            Jw = Jk / sk[:, None]
            F += Jw.T @ Jw
            continue
        P = pixels[idx]
        du = (P[:, None, 0] - P[None, :, 0]) / lk[0]
        dv = (P[:, None, 1] - P[None, :, 1]) / lk[1]
        C = matern32(np.sqrt(du ** 2 + dv ** 2)) * np.outer(sk, sk)
        C[np.diag_indices_from(C)] *= 1.0 + jitter
        cf = cho_factor(C, lower=True)
        F += Jk.T @ cho_solve(cf, Jk)
    return F

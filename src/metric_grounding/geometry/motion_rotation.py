"""motion0 (D-A38), estimation side: corner tracks and the rotation between two frames of a moving camera.

Conventions: ``c`` is the past camera centre in the reference camera frame and ``R`` maps past-camera to
reference-camera coordinates, so a point X (reference frame) lies at R^T (X - c) in the past camera.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def detect_corners(img: np.ndarray, grid: Sequence[int], per_bucket: int, quality: float, block: int, border: int = 16) -> np.ndarray:
    """The strongest corners of every bucket of a ``grid`` (columns, rows): (N, 2) float32 pixel positions."""
    e = cv2.cornerMinEigenVal(img, block, ksize=3)
    peak = (e == cv2.dilate(e, np.ones((9, 9), np.uint8))) & (e > quality * float(np.percentile(e, 99.9)))
    peak[:border], peak[-border:], peak[:, :border], peak[:, -border:] = False, False, False, False
    v, u = np.nonzero(peak)
    h, w = img.shape
    key = (v * grid[1] // h) * grid[0] + u * grid[0] // w
    order = np.lexsort((-e[v, u], key))
    v, u, key = v[order], u[order], key[order]
    first = np.r_[True, key[1:] != key[:-1]] if key.size else np.array([], bool)
    rank = np.arange(key.size) - np.maximum.accumulate(np.where(first, np.arange(key.size), 0))
    k = rank < per_bucket
    return np.stack([u[k], v[k]], axis=1).astype(np.float32)


def lk_step(a: np.ndarray, b: np.ndarray, p: np.ndarray, window: int, levels: int, fb_max: float) -> Tuple[np.ndarray, np.ndarray]:
    """Pyramidal LK from image a to image b with the forward-backward check: (positions in b, ok mask)."""
    if len(p) == 0:
        return p.copy(), np.zeros(0, bool)
    kw = {"winSize": (window, window), "maxLevel": levels,
          "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)}
    q, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, p.reshape(-1, 1, 2), None, **kw)
    r, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **kw)
    q, r = q.reshape(-1, 2), r.reshape(-1, 2)
    h, w = b.shape
    ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm(r - p, axis=1) <= fb_max)
    ok &= (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] <= w - 1) & (q[:, 1] <= h - 1)
    return q, ok


def _sample(img: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x0, y0 = x.floor(), y.floor()
    fx, fy = x - x0, y - y0
    f, w = img.reshape(-1), img.shape[1]
    i = y0.long() * w + x0.long()
    return (f[i] * (1 - fx) + f[i + 1] * fx) * (1 - fy) + (f[i + w] * (1 - fx) + f[i + w + 1] * fx) * fy


@torch.no_grad()
def align_to_reference(ref: np.ndarray, past: np.ndarray, p: np.ndarray, q: np.ndarray, half: int, iters: int, min_zncc: float,
                       max_shift: float, scale0: Optional[np.ndarray] = None, device: str = "cpu"
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align the reference patch around every ``p`` with the past image near ``q``: position, isotropic scale, gain, bias.

    Gauss-Newton on (dx, dy, log scale) with gain and bias projected out. Returns the refined positions, the ok mask
    (within ``max_shift`` of ``q``, inside the image, ZNCC of at least ``min_zncc``) and the scales.
    """
    ten = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)      # noqa: E731
    ref, past, p, q = ten(ref), ten(past), ten(p), ten(q)
    n, (h, w) = len(p), past.shape
    g = torch.arange(-half, half + 1, dtype=torch.float64, device=device)
    gy, gx = (a.reshape(-1) for a in torch.meshgrid(g, g, indexing="ij"))
    pos, ls = q.clone(), torch.zeros(n, dtype=torch.float64, device=device) if scale0 is None else ten(scale0).log()

    def norm(a):
        a = a - a.mean(1, keepdim=True)
        return a / a.norm(dim=1, keepdim=True).clamp_min(1e-6)

    def inside(x, y, m):
        return (x.amin(1) >= m) & (y.amin(1) >= m) & (x.amax(1) < w - 2 - m) & (y.amax(1) < h - 2 - m)

    x, y = p[:, :1] + gx, p[:, 1:] + gy
    ok = inside(x, y, 0)
    x, y = x.clamp(0, w - 2), y.clamp(0, h - 2)
    A = norm(_sample(ref, x, y))
    zncc = torch.full((n,), -1.0, dtype=torch.float64, device=device)
    for it in range(iters + 1):
        s = ls.exp()[:, None]
        X, Y = pos[:, :1] + s * gx, pos[:, 1:] + s * gy
        ok &= inside(X, Y, 1) & (ls.abs() < 2.0) & ((pos - q).norm(dim=1) <= max_shift)
        X, Y = X.clamp(1, w - 3), Y.clamp(1, h - 3)                       # failed points stay in the batch, clamped
        raw = _sample(past, X, Y)
        B = norm(raw)
        zncc = (A * B).sum(1)
        if it == iters:
            break
        Ix, Iy = (_sample(past, X + 1, Y) - _sample(past, X - 1, Y)) / 2, (_sample(past, X, Y + 1) - _sample(past, X, Y - 1)) / 2
        J = torch.stack([Ix, Iy, (Ix * gx + Iy * gy) * s], 2)
        J = J - J.mean(1, keepdim=True)
        J = J - B[:, :, None] * torch.einsum("ij,ijk->ik", B, J)[:, None, :]           # gain projected out
        r = (A - B) * (raw - raw.mean(1, keepdim=True)).norm(dim=1, keepdim=True).clamp_min(1e-6)
        M = torch.einsum("nij,nik->njk", J, J) + 1e-3 * torch.eye(3, dtype=torch.float64, device=device)
        d = torch.linalg.solve(M, torch.einsum("nij,ni->nj", J, r)[:, :, None])[:, :, 0]
        step = torch.cat([d[:, :2].clamp(-2, 2), d[:, 2:].clamp(-0.2, 0.2)], 1) * ok[:, None]
        pos, ls = pos + step[:, :2], ls + step[:, 2]
    return pos.cpu().numpy(), (ok & (zncc >= min_zncc)).cpu().numpy(), ls.exp().cpu().numpy()


def local_scale(p: np.ndarray, q: np.ndarray, k: int = 8) -> np.ndarray:
    """Local image scale of the tracks p -> q: median ratio of the distances to the k nearest neighbours in p."""
    from scipy.spatial import cKDTree

    n = len(p)
    if n < 3:
        return np.ones(n)
    d, i = cKDTree(p).query(p, k=min(k + 1, n))
    dq = np.linalg.norm(q[i[:, 1:]] - q[:, None], axis=2)
    return np.clip(np.median(dq / np.maximum(d[:, 1:], 1e-6), axis=1), 0.2, 2.0)


def bearings(p: np.ndarray, intr: Mapping[str, float]) -> np.ndarray:
    """Rays (x, y, 1) of pixel positions."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([(p[:, 0] - intr["cx"]) / intr["fx"], (p[:, 1] - intr["cy"]) / intr["fy"], np.ones(len(p))], axis=1)


def sampson_px(R: np.ndarray, c: np.ndarray, f_ref: np.ndarray, f_past: np.ndarray, focal: float) -> np.ndarray:
    """Signed Sampson error in pixels of the constraint f_ref . (c x R f_past) = 0."""
    c = np.asarray(c, dtype=np.float64) / np.linalg.norm(c)
    cx = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
    E = cx @ R
    a, b = f_past @ E.T, f_ref @ E
    den = np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2 + b[:, 0] ** 2 + b[:, 1] ** 2)
    return (f_ref * a).sum(1) / np.maximum(den, 1e-12) * focal


def _rotation_only(f_ref: np.ndarray, f_past: np.ndarray) -> np.ndarray:
    """Robust rotation that aligns the rays, ignoring parallax (starting point only)."""
    a, b = (f / np.linalg.norm(f, axis=1, keepdims=True) for f in (f_ref, f_past))
    w = np.ones(len(a))
    for _ in range(15):
        U, _, Vt = np.linalg.svd((a * w[:, None]).T @ b)
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        w = 1.0 / (np.linalg.norm(a - b @ R.T, axis=1) + 2e-3)
    return R


def ref_depth_sign(R: np.ndarray, c: np.ndarray, f_ref: np.ndarray, f_past: np.ndarray) -> float:
    """+1 if most rays meet in front of the reference camera for the centre ``c``, -1 if they do for ``-c``."""
    g = f_past @ R.T
    a, b = np.cross(f_ref, g), np.cross(np.broadcast_to(c, g.shape), g)
    return 1.0 if np.median(np.sign((a * b).sum(1))) >= 0 else -1.0


def _essential_start(f_ref: np.ndarray, f_past: np.ndarray, focal: float, seed: int):
    """(R, c direction) of a RANSAC essential matrix, or None. A starting point only."""
    cv2.setRNGSeed(int(seed))
    a, b = f_past[:, :2].copy(), f_ref[:, :2].copy()
    E, m = cv2.findEssentialMat(a, b, np.eye(3), method=cv2.RANSAC, prob=0.9999, threshold=1.0 / focal)
    if E is None or E.shape != (3, 3):
        return None
    _, R, t, _ = cv2.recoverPose(E, a, b, np.eye(3), mask=m)
    return R, t.ravel()


def _fit(starts, f_ref, f_past, focal, loss_scale, free_direction):
    """Best local minimum of the robust Sampson cost over ``starts`` = [(R, c)]; c moves only if ``free_direction``."""
    best = None
    for R0, c0 in starts:
        t0 = np.asarray(c0, dtype=np.float64) / np.linalg.norm(c0)
        side = np.linalg.svd(t0[None])[2][1:]                           # tangent plane of the translation direction

        def unpack(x, R0=R0, t0=t0, side=side):
            c = t0 + (x[3:] @ side if free_direction else 0.0)
            return Rotation.from_rotvec(x[:3]).as_matrix() @ R0, c / np.linalg.norm(c)

        res = least_squares(lambda x: sampson_px(*unpack(x), f_ref, f_past, focal), np.zeros(5 if free_direction else 3),
                            loss="cauchy", f_scale=loss_scale, x_scale=1e-3, max_nfev=60)
        if best is None or res.cost < best[0]:
            best = (res.cost, *unpack(res.x))
    return best[1], best[2]


def estimate_rotation(p_ref: np.ndarray, p_past: np.ndarray, intr: Mapping[str, float], c_true: np.ndarray, mode: str,
                      loss_scale: float, inlier_px: float, min_tracks: int,
                      init: Optional[Tuple[np.ndarray, np.ndarray]] = None, seed: int = 0) -> Dict[str, object]:
    """Rotation of a past frame from its tracks.

    ``rot3``: the translation vector ``c_true`` is given. ``rot5``: only its length is used; the direction is estimated
    together with the rotation. The robust cost has local minima, so it is minimised from several image-based starts
    (ray alignment, RANSAC essential matrix, and ``init`` = (R, c) extrapolated from a nearer past frame). Also fits two
    random halves of the tracks from the full solution (their rotation difference is ``half_diff_deg``).
    """
    n = len(p_ref)
    out = {"R": None, "c": None, "tracks": n, "inlier_rate": float("nan"), "half_diff_deg": float("nan")}
    if mode not in ("rot3", "rot5"):
        raise ValueError(mode)
    if n < min_tracks:
        return out
    c_true = np.asarray(c_true, dtype=np.float64)
    length, free = float(np.linalg.norm(c_true)), mode == "rot5"
    fr, fp = bearings(p_ref, intr), bearings(p_past, intr)
    focal = 0.5 * (intr["fx"] + intr["fy"])
    back = np.array([0.0, 0.0, -1.0])
    starts = [(_rotation_only(fr, fp), back)]
    ess = _essential_start(fr, fp, focal, seed)
    starts += [] if ess is None else [ess]
    starts += [] if init is None else [(np.asarray(init[0]), np.asarray(init[1]))]
    if not free:
        starts = [(R, c_true) for R, _ in starts]
    R, c = _fit(starts, fr, fp, focal, loss_scale, free)
    if free:
        c = c * ref_depth_sign(R, c, fr, fp)
    e = np.abs(sampson_px(R, c, fr, fp, focal))
    perm = np.random.default_rng(seed).permutation(n)
    Ra, Rb = (_fit([(R, c)], fr[i], fp[i], focal, loss_scale, free)[0] for i in (perm[: n // 2], perm[n // 2:]))
    out.update(R=R, c=c * length, inlier_rate=float((e <= inlier_px).mean()), half_diff_deg=rotation_angle_deg(Ra, Rb))
    return out


def rotation_angle_deg(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(A.T @ B).as_rotvec())))

"""motion0 (D-A38), estimation side: multi-image plane sweep of image cells for a moving camera (torch).

A cell is assumed to have one depth z (camera Z of the reference frame). For every hypothesis the window around the cell
is projected into the past images with the given rotations ``R`` (past -> reference) and past camera centres ``c``
(reference frame), X_past = R^T (z K^-1 x - c), and compared with ZNCC. Hypotheses are uniform in the projective depth
w = z / (z + T), in which the image motion along the epipolar line is close to uniform.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def _project(z: torch.Tensor, rays: torch.Tensor, R: torch.Tensor, c: torch.Tensor, intr: Mapping[str, float]):
    """Pixel columns, rows and depth, each (n, D, px), in the past image of z (D) times rays (n, px, 3)."""
    M, b = rays @ R, c @ R                                 # row vectors: (R^T v)^T = v^T R
    zc = z[None, :, None] * M[:, None, :, 2] - b[2]
    inv = 1.0 / zc.clamp_min(1e-3)
    u = (z[None, :, None] * M[:, None, :, 0] - b[0]).mul_(inv).mul_(intr["fx"]).add_(intr["cx"])
    v = (z[None, :, None] * M[:, None, :, 1] - b[1]).mul_(inv).mul_(intr["fy"]).add_(intr["cy"])
    return u, v, zc


def hypothesis_counts(centers: np.ndarray, intr: Mapping[str, float], R: np.ndarray, c: np.ndarray, z_range: Sequence[float],
                      step_px: float, size: Sequence[int], margin_px: float) -> np.ndarray:
    """Hypotheses per cell so that no step moves the cell centre by more than ``step_px`` in the farthest past image.

    Only the part of the range that projects into that image (``size`` = width, height, plus a margin) counts."""
    T = float(np.linalg.norm(c))
    w = np.linspace(z_range[0] / (z_range[0] + T), z_range[1] / (z_range[1] + T), 257)
    z = T * w / (1 - w)
    rays = np.stack([(centers[:, 0] - intr["cx"]) / intr["fx"], (centers[:, 1] - intr["cy"]) / intr["fy"], np.ones(len(centers))], 1)
    X = (z[None, :, None] * rays[:, None] - c) @ R
    zc = np.maximum(X[..., 2], 1e-3)
    uv = np.stack([X[..., 0] / zc * intr["fx"] + intr["cx"], X[..., 1] / zc * intr["fy"] + intr["cy"]], -1)
    seen = (X[..., 2] > 0.1) & (uv > -margin_px).all(-1) & (uv < np.asarray(size) + margin_px).all(-1)
    speed = np.linalg.norm(np.diff(uv, axis=1), axis=2) * (seen[:, 1:] | seen[:, :-1])
    longest = speed.max(1) * 256                                             # the largest local speed over the visible range
    return np.maximum(np.ceil(longest / step_px).astype(int) + 1, 16)


@torch.no_grad()
def sweep_cells(ref: torch.Tensor, past: torch.Tensor, centers: np.ndarray, window: int, intr: Mapping[str, float],
                R: np.ndarray, c: np.ndarray, rows: Mapping[str, Sequence[int]], z_range: Sequence[float], step_px: float,
                min_valid_share: float, second_gap_px: float, far: int, max_samples: int = 24_000_000,
                usable: Sequence[bool] | None = None) -> Dict[str, Dict[str, np.ndarray]]:
    """Depth, peak ZNCC and peak ratio of every cell for every row and merge rule.

    ``ref`` (H, W) and ``past`` (P, H, W) are float32 grey images on one device; ``centers`` (N, 2) pixel positions of the
    window centres; ``R`` (P, 3, 3), ``c`` (P, 3); ``rows``: name -> indices into the P images; ``far`` the image that sets
    the step length; images with ``usable`` False count as not seeing the cell. Returns ``{f"{row}|{merge}": {"z", "zncc", "second_ratio"}}`` with NaN / -1 where nothing is valid.
    """
    dev, (H, W), P, N = ref.device, ref.shape, len(past), len(centers)
    T = float(np.linalg.norm(c[far]))
    w_lo, w_hi = z_range[0] / (z_range[0] + T), z_range[1] / (z_range[1] + T)
    keys = [f"{r}|{m}" for r in rows for m in ("mean", "median")]
    out = {k: {"z": np.full(N, np.nan), "zncc": np.full(N, -1.0), "second_ratio": np.full(N, np.nan)} for k in keys}
    cnt = hypothesis_counts(centers, intr, R[far], c[far], z_range, step_px, (W, H), window)
    cnt = (np.ceil(cnt / 64) * 64).astype(int)                                # few distinct sizes, never fewer steps
    off = torch.arange(window, device=dev, dtype=torch.float32) - (window - 1) / 2
    oy, ox = torch.meshgrid(off, off, indexing="ij")
    px = window * window
    Rt, ct = torch.as_tensor(R, dtype=torch.float32, device=dev), torch.as_tensor(c, dtype=torch.float32, device=dev)
    size = torch.tensor([W, H], device=dev, dtype=torch.float32)
    order = np.argsort(cnt, kind="stable")
    i = 0
    while i < N:
        D = int(cnt[order[i]])
        same = int((cnt[order[i:]] == D).sum())
        n = min(same, max(1, max_samples // (D * px)))
        sel = order[i:i + n]
        i += n
        ce = torch.as_tensor(centers[sel], dtype=torch.float32, device=dev)
        u, v = ce[:, 0, None] + ox.reshape(1, -1), ce[:, 1, None] + oy.reshape(1, -1)          # (n, px)
        ref_in = (u.amin(1) >= 0) & (v.amin(1) >= 0) & (u.amax(1) <= W - 1) & (v.amax(1) <= H - 1)
        g = torch.stack([u, v], -1)
        a = F.grid_sample(ref[None, None], (2 * g / (size - 1) - 1)[None], mode="bilinear", align_corners=True)[0, 0]
        a = a - a.mean(1, keepdim=True)
        sa = a.norm(dim=1, keepdim=True)
        a = torch.where(sa > 1.0, a / sa.clamp_min(1e-6), torch.zeros_like(a))
        rays = torch.stack([(u - intr["cx"]) / intr["fx"], (v - intr["cy"]) / intr["fy"], torch.ones_like(u)], -1)
        w = torch.linspace(w_lo, w_hi, D, device=dev, dtype=torch.float64)
        z = (T * w / (1 - w)).float()
        score = torch.empty(P, n, D, device=dev)
        for k in range(P):
            if usable is not None and not usable[k]:
                score[k] = float("nan")
                continue
            pu, pv, zc = _project(z, rays, Rt[k], ct[k], intr)                                  # (n, D, px)
            inside = (zc.amin(-1) > 0.1) & (pu.amin(-1) >= 0) & (pv.amin(-1) >= 0) & (pu.amax(-1) <= W - 1) & (pv.amax(-1) <= H - 1)
            inside &= ref_in[:, None]
            del zc
            g = torch.stack([pu.mul_(2 / (W - 1)).sub_(1), pv.mul_(2 / (H - 1)).sub_(1)], -1).reshape(1, n * D, px, 2)
            del pu, pv
            b = F.grid_sample(past[k][None, None], g, mode="bilinear", align_corners=True)[0, 0].reshape(n, D, px)
            del g
            b = b - b.mean(-1, keepdim=True)
            s = (a[:, None] * b).sum(-1) / b.norm(dim=-1).clamp_min(1.0)
            score[k] = torch.where(inside, s, torch.full_like(s, float("nan")))
        for name, use in rows.items():
            S = score[list(use)]
            good = torch.isfinite(S).sum(0) >= max(1, int(np.ceil(min_valid_share * len(use))))
            for merge in ("mean", "median"):
                m = torch.nanmean(S, 0) if merge == "mean" else torch.nanquantile(S, 0.5, dim=0)
                m = torch.where(good, m, torch.full_like(m, -1.0))
                _peaks(m, w_lo, w_hi, T, step_px, second_gap_px, sel, out[f"{name}|{merge}"])
    return out


def _peaks(m: torch.Tensor, w_lo: float, w_hi: float, T: float, step_px: float, gap_px: float, sel: np.ndarray, out: Dict[str, np.ndarray]) -> None:
    """Best hypothesis with a parabola through its neighbours, and the best score outside +-gap relative to it."""
    n, D = m.shape
    best, j = m.max(1)
    jm = j.clamp(1, D - 2)
    r = torch.arange(n, device=m.device)
    y0, y1, y2 = m[r, jm - 1], m[r, jm], m[r, jm + 1]
    den = y0 - 2 * y1 + y2
    d = torch.where((den < -1e-9) & (jm == j) & (y0 > -1) & (y2 > -1), 0.5 * (y0 - y2) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
    w = w_lo + (j.double() + d.double()) * (w_hi - w_lo) / (D - 1)
    gap = max(1, int(np.ceil(gap_px / step_px)))
    far = (torch.arange(D, device=m.device)[None] - j[:, None]).abs() > gap
    second = torch.where(far, m, torch.full_like(m, -1.0)).amax(1)
    ok = (best > -1).cpu().numpy()
    z = (T * w / (1 - w)).cpu().numpy()
    out["z"][sel[ok]] = z[ok]
    out["zncc"][sel] = best.cpu().numpy()
    out["second_ratio"][sel[ok]] = (second / best.clamp_min(1e-6)).cpu().numpy()[ok]


def predicted_rel_error(z: np.ndarray, centers: np.ndarray, R: np.ndarray, c: np.ndarray, intr: Mapping[str, float],
                        rotation_sigma_deg: float, match_sigma_px: float = 0.5) -> np.ndarray:
    """e (z + T)^2 / (r T z): relative depth error of an image error e (matching and rotation) along the parallax.

    r is the pixel distance of the cell to the focus of expansion in the reference image."""
    T = float(np.linalg.norm(c))
    foe = np.array([c[0] / c[2] * intr["fx"] + intr["cx"], c[1] / c[2] * intr["fy"] + intr["cy"]])
    r = np.linalg.norm(centers - foe, axis=1)
    e = float(np.hypot(match_sigma_px, np.radians(rotation_sigma_deg) * intr["fx"]))
    return e * (z + T) ** 2 / (np.maximum(r, 1e-6) * T * z)


def cell_centers(cells: Sequence[Mapping], cell_px: int) -> np.ndarray:
    """Centre pixel position (u, v) of the cells; pixel centres have integer coordinates."""
    return np.array([[(int(k["col"]) + 0.5) * cell_px - 0.5, (int(k["row"]) + 0.5) * cell_px - 0.5] for k in cells], dtype=np.float64)


def group_rows(rows_cfg: Mapping[str, Sequence[int]], offsets: Sequence[int]) -> Dict[str, List[int]]:
    """Row name -> indices into the list of past offsets."""
    return {k: [list(offsets).index(o) for o in v] for k, v in rows_cfg.items()}

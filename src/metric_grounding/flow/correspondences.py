"""Sparse flow correspondences on a fixed pixel grid (Blueprint A, T7; decisions D-A7, D-A13).

A frame pair is ``(s, t)`` with ``s = t - gap`` (past frame first, ``data.sequences.
causal_pairs``). Two dense flows are computed with SEA-RAFT:

- ``flow_ts``: from the later frame t to the earlier frame s (``model(I_t, I_s)``);
- ``flow_st``: from s to t (``model(I_s, I_t)``), used only for the cycle check.

The stored correspondences live on a regular grid of frame t (rows ``offset + k * stride``,
columns likewise; pixel indices are pixel centres). For a grid pixel p = (u, v) of frame t:

- ``flow``  = ``flow_ts[v, u]``; its match in frame s is ``q = p + flow``;
- ``cycle`` = ``flow_ts(p) + flow_st(q)`` with ``flow_st`` bilinearly interpolated at q
  (zero for a perfectly consistent pair); NaN if q lies outside frame s;
- ``info``  = the raw SEA-RAFT uncertainty channels of ``flow_ts`` at p.

No threshold is applied here: road / non-road selection and the cycle and uncertainty gates
are chosen downstream on development drives only (T8) and applied unchanged to test drives.
This module is pure NumPy and needs no GPU.
"""

from __future__ import annotations

import io
from typing import Dict, Tuple

import numpy as np

# Per-pair array names and dtypes of a sparse file (``sparse_g<gap>/<frame_t>.npz``).
SPARSE_FIELDS = {"rows": np.int32, "cols": np.int32, "flow": np.float32,
                 "cycle": np.float16, "info": np.float16}
DENSE_FIELDS = {"flow_ts": np.float32, "flow_st": np.float32}


def grid_indices(height: int, width: int, stride: int, offset: int) -> Tuple[np.ndarray, np.ndarray]:
    """Row and column indices of the grid: ``offset, offset + stride, ... < size``."""
    if stride < 1 or not 0 <= offset < stride:
        raise ValueError("need stride >= 1 and 0 <= offset < stride")
    if height <= offset or width <= offset:
        raise ValueError("image smaller than the grid offset")
    return (np.arange(offset, height, stride, dtype=np.int32),
            np.arange(offset, width, stride, dtype=np.int32))


def bilinear_sample(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of ``field`` (H, W, C) at pixel-centre coordinates (x, y).

    x is the column and y the row coordinate; integer values hit pixel centres exactly.
    Points outside ``[0, W-1] x [0, H-1]`` (or non-finite) give NaN. Returns float64
    (..., C) with the shape of x.
    """
    field = np.asarray(field, dtype=np.float64)
    if field.ndim != 3:
        raise ValueError("field must be (H, W, C)")
    h, w, c = field.shape
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    out = np.full(x.shape + (c,), np.nan, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    if not ok.any():
        return out
    xs, ys = x[ok], y[ok]
    x0 = np.minimum(np.floor(xs).astype(np.int64), w - 2) if w > 1 else np.zeros_like(xs, np.int64)
    y0 = np.minimum(np.floor(ys).astype(np.int64), h - 2) if h > 1 else np.zeros_like(ys, np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    ax = (xs - x0)[:, None]
    ay = (ys - y0)[:, None]
    f00 = field[y0, x0]
    f01 = field[y0, x1]
    f10 = field[y1, x0]
    f11 = field[y1, x1]
    out[ok] = ((1 - ay) * ((1 - ax) * f00 + ax * f01) + ay * ((1 - ax) * f10 + ax * f11))
    return out


def sparse_correspondences(flow_ts: np.ndarray, flow_st: np.ndarray, info_ts: np.ndarray,
                           stride: int, offset: int) -> Dict[str, np.ndarray]:
    """Grid correspondences of one pair (module docstring); arrays in ``SPARSE_FIELDS`` dtypes.

    ``flow``, ``cycle`` and ``info`` have shape (len(rows), len(cols), C). ``flow`` is an exact
    copy of ``flow_ts`` at the grid pixels.
    """
    flow_ts = np.asarray(flow_ts)
    flow_st = np.asarray(flow_st)
    info_ts = np.asarray(info_ts)
    if flow_ts.dtype != np.float32 or flow_st.dtype != np.float32:
        raise ValueError("flows must be float32")
    h, w = flow_ts.shape[:2]
    if flow_ts.shape != (h, w, 2) or flow_st.shape != (h, w, 2) or info_ts.shape != (h, w, 4):
        raise ValueError("expected flow (H, W, 2) twice and info (H, W, 4) of one size")
    rows, cols = grid_indices(h, w, stride, offset)
    flow = flow_ts[np.ix_(rows, cols)]                        # exact copy, float32
    u = cols[None, :].astype(np.float64) + flow[..., 0].astype(np.float64)
    v = rows[:, None].astype(np.float64) + flow[..., 1].astype(np.float64)
    back = bilinear_sample(flow_st, u, v)                     # NaN outside frame s
    cycle = flow.astype(np.float64) + back
    info = info_ts[np.ix_(rows, cols)]
    return {"rows": rows.astype(SPARSE_FIELDS["rows"]),
            "cols": cols.astype(SPARSE_FIELDS["cols"]),
            "flow": np.ascontiguousarray(flow, dtype=SPARSE_FIELDS["flow"]),
            "cycle": np.ascontiguousarray(cycle, dtype=SPARSE_FIELDS["cycle"]),
            "info": np.ascontiguousarray(info, dtype=SPARSE_FIELDS["info"])}


def pair_summary(sparse: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Descriptive numbers of one pair for the per-pair CSV (no gate is derived from them)."""
    flow = sparse["flow"].astype(np.float64)
    cyc = np.linalg.norm(sparse["cycle"].astype(np.float64), axis=-1)
    fin = np.isfinite(cyc)
    n = int(cyc.size)
    return {"n_grid": n,
            "n_cycle_finite": int(fin.sum()),
            "flow_median_px": float(np.median(np.linalg.norm(flow, axis=-1))),
            "cycle_median_px": float(np.median(cyc[fin])) if fin.any() else float("nan"),
            "frac_cycle_lt_1px": float((cyc[fin] < 1.0).sum() / n)}


def npz_bytes(arrays: Dict[str, np.ndarray]) -> bytes:
    """Uncompressed ``.npz`` bytes (``np.savez``; zip entries carry the fixed 1980 date, so the
    bytes depend only on the arrays)."""
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def check_fields(arrays: Dict[str, np.ndarray], spec: Dict[str, type]) -> None:
    """Raise unless ``arrays`` has exactly the names and dtypes of ``spec``."""
    if set(arrays) != set(spec):
        raise ValueError(f"arrays {sorted(arrays)} != expected {sorted(spec)}")
    for k, dt in spec.items():
        if arrays[k].dtype != np.dtype(dt):
            raise ValueError(f"{k}: dtype {arrays[k].dtype} != {np.dtype(dt)}")

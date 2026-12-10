"""M3: M2 plus causal smoothing (strong naive baseline; config ``t9_selfcal_dev.yaml`` ``m3``).

Input per frame: the M2 state ``(l, phi, psi)`` (``decompose_b0`` of the road fit) or None
where M2 is invalid. Output per frame: the smoothed state, or None before the first valid M2.
Invalid frames hold the last output.

- ``ema``: ``x_t = x_{t-1} + alpha (z_t - x_{t-1})``; ``alpha = 1`` reproduces M2 (with hold).
- ``running_median``: component-wise median of the last ``w`` valid M2 values.

Causal: frame t uses M2 values of frames <= t only. No ground truth is used here.
"""

from __future__ import annotations

from collections import deque
from typing import List, Optional, Sequence

import numpy as np


def ema(z: Sequence[Optional[np.ndarray]], alpha: float) -> List[Optional[np.ndarray]]:
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    out, x = [], None
    for zi in z:
        if zi is not None:
            zi = np.asarray(zi, dtype=np.float64)
            x = zi.copy() if x is None else x + alpha * (zi - x)
        out.append(None if x is None else x.copy())
    return out


def running_median(z: Sequence[Optional[np.ndarray]], w: int) -> List[Optional[np.ndarray]]:
    if w < 1:
        raise ValueError("window must be >= 1")
    out, buf, x = [], deque(maxlen=int(w)), None
    for zi in z:
        if zi is not None:
            buf.append(np.asarray(zi, dtype=np.float64))
            x = np.median(np.stack(buf), axis=0)
        out.append(None if x is None else x.copy())
    return out

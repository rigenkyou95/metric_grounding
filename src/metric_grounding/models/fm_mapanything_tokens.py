"""MapAnything wrapper that also returns the full patch-token map of view 0 (alpha'-0 plan v2.1, Section 2.1).

Subclass of ``models/fm_mapanything.MapAnythingWindow`` (unchanged): one more forward hook on the
information-sharing module keeps ``final.features[0]`` (B, C, h, w), the last-block patch tokens of view 0, which
:meth:`run_tokens` returns as a float16 array (h, w, C). Everything else is the parent's single-view output.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .fm_mapanything import MapAnythingWindow


class MapAnythingTokens(MapAnythingWindow):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tok = None
        self.model.info_sharing.register_forward_hook(self._hook_tokens)

    def _hook_tokens(self, module, inputs, output):
        final = output[0] if isinstance(output, tuple) else output
        self._tok = final.features[0].detach()

    def run_tokens(self, image: np.ndarray, intrinsics: Optional[Dict[str, float]]) -> Dict[str, object]:
        """Single view: parent outputs plus ``tokens`` (h, w, C) float16."""
        self._tok = None
        try:
            out = self.run([image], None if intrinsics is None else [intrinsics], mv_conf_thresh=None)
            if self._tok is None:
                raise RuntimeError("token hook did not fire")
            t = self._tok[0].float().permute(1, 2, 0).contiguous().cpu().numpy().astype(np.float16)
        finally:
            self._tok = None
        out["tokens"] = t
        return out

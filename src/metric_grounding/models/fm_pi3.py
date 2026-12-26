"""pi3 (``yyfz233/Pi3``) window wrapper for motion1 row D2 (D-A39). Environment ``mg-ff3d``; the model code is the copy inside
pip ``mapanything``. It takes RGB crops in [0, 1] without intrinsics and returns points up to one common scale."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import numpy as np


class Pi3Window:
    def __init__(self, weights_dir: Path, device: str = "cuda"):
        import torch
        from mapanything.models.external.pi3.layers import attention
        from mapanything.models.external.pi3.models.pi3 import Pi3
        from torch.nn.attention import SDPBackend

        if not torch.backends.cuda.is_flash_attention_available():
            # the layers ask for the flash kernel only; this PyTorch build has none. The other kernels compute the same
            # function. Only the name inside the imported module is replaced; the installed package stays as it is.
            other = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
            attention.SDPBackend = SimpleNamespace(FLASH_ATTENTION=other, EFFICIENT_ATTENTION=SDPBackend.EFFICIENT_ATTENTION, MATH=SDPBackend.MATH)
        self.torch, self.device = torch, device
        self.model = Pi3.from_pretrained(str(weights_dir), local_files_only=True).to(device).eval()

    def depth(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """uint8 RGB crops (same size, sides multiples of 14) -> camera-Z depth (N, H, W), one unknown common scale."""
        torch = self.torch
        x = torch.from_numpy(np.stack(images)).to(self.device).permute(0, 3, 1, 2).float()[None] / 255.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(x)
        return out["local_points"][0, ..., 2].float().cpu().numpy()

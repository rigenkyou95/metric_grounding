"""SEA-RAFT optical flow (vendored at ``third_party/SEA-RAFT``, pinned; decision D-A2).

``SeaRaft(weights, eval_cfg)`` builds the upstream ``RAFT`` network from the upstream JSON
config, loads a ``model.safetensors`` checkpoint (:func:`load_state_dict_checked`) after checking its
SHA256, and returns, for a batch of image pairs, the final-iteration flow and the
uncertainty output exactly as upstream ``custom.py::calc_flow`` does with ``scale = 0``
(native resolution, no resizing):

    output = model(image1, image2, iters=args.iters, test_mode=True)
    flow, info = output['flow'][-1], output['info'][-1]

- Input: uint8 RGB images (H, W, 3), converted to float32 in [0, 255] (upstream normalises to
  [-1, 1] inside ``RAFT.forward`` and pads to a multiple of 8 with replicate padding).
- ``flow``: float32 (H, W, 2), (dx, dy) in pixels; pixel (row v, col u) of image1 moves to
  (u + dx, v + dy) in image2. Pixel indices are pixel centres.
- ``info``: float32 (H, W, 4), the raw mixture-of-Laplace head: channels 0-1 are the mixture
  weight logits, channel 2 the raw log-scale of the large component (upstream clamps it to
  [0, var_max]), channel 3 that of the small component (clamped to [var_min, 0]). Stored raw;
  :func:`expected_log_b` gives the upstream uncertainty heat map.

The two ResNet feature encoders are constructed with ``init_weight=False`` (upstream passes
``True``, which downloads torchvision ImageNet weights at construction time). The strict
checked load overwrites every parameter and buffer, so this has no effect on the output;
a unit test checks that the checkpoint covers the whole state dict.

Determinism: :func:`set_deterministic` sets cuDNN to deterministic algorithms without
benchmarking; the run records whether a re-run is bitwise identical (T7 acceptance).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional, Sequence, Tuple, Union
from unittest import mock

import numpy as np

from metric_grounding.utils.hashing import sha256_file

PathLike = Union[str, Path]
SEA_RAFT_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "SEA-RAFT"
_CORE = SEA_RAFT_ROOT / "core"
# Top-level module names of the upstream code (it imports them without a package prefix).
_UPSTREAM_MODULES = ("raft", "update", "corr", "extractor", "layer", "utils", "utils.utils")


def load_eval_config(path: PathLike) -> SimpleNamespace:
    """The upstream JSON config as an attribute namespace (upstream ``json_to_args``)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return SimpleNamespace(**data)


def _import_upstream():
    """Import upstream ``raft`` and ``extractor`` from ``third_party/SEA-RAFT/core``.

    Raises if a module of the same top-level name is already imported from elsewhere, so the
    vendored code cannot be shadowed silently.
    """
    for name in _UPSTREAM_MODULES:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        origin = Path(getattr(mod, "__file__", "") or "").resolve()
        if _CORE not in origin.parents:
            raise RuntimeError(f"module {name!r} is already imported from {origin}; "
                               "it would shadow the vendored SEA-RAFT code")
    if str(_CORE) not in sys.path:
        sys.path.insert(0, str(_CORE))
    import extractor as sr_extractor  # noqa: WPS433
    import raft as sr_raft  # noqa: WPS433
    for mod in (sr_extractor, sr_raft):
        if _CORE not in Path(mod.__file__).resolve().parents:
            raise RuntimeError(f"{mod.__name__} imported from {mod.__file__}, not {_CORE}")
    return sr_raft, sr_extractor


def set_deterministic(torch_module) -> Dict[str, object]:
    """cuDNN deterministic, no benchmark; returns the settings for the manifest."""
    torch_module.backends.cudnn.deterministic = True
    torch_module.backends.cudnn.benchmark = False
    return {"cudnn_deterministic": True, "cudnn_benchmark": False,
            "cudnn_allow_tf32": bool(torch_module.backends.cudnn.allow_tf32),
            "cuda_matmul_allow_tf32": bool(torch_module.backends.cuda.matmul.allow_tf32)}


def expected_log_b(info: np.ndarray, var_min: float = 0.0, var_max: float = 10.0) -> np.ndarray:
    """Upstream uncertainty heat map (``custom.py::get_heatmap``) from raw ``info`` (..., 4).

    ``sum_k softmax(w)_k * clamp(log b_k)`` with the large component clamped to
    [0, var_max] and the small one to [var_min, 0]; float64.
    """
    info = np.asarray(info, dtype=np.float64)
    if info.shape[-1] != 4:
        raise ValueError("info must have 4 channels in the last axis")
    w = info[..., :2]
    w = np.exp(w - w.max(axis=-1, keepdims=True))
    w = w / w.sum(axis=-1, keepdims=True)
    lb0 = np.clip(info[..., 2], 0.0, var_max)
    lb1 = np.clip(info[..., 3], var_min, 0.0)
    return w[..., 0] * lb0 + w[..., 1] * lb1


def load_state_dict_checked(net, state) -> list:
    """Load ``state`` into ``net``; every parameter and buffer must come from ``state``.

    The checkpoint is a safetensors file, which stores a tensor shared by two module paths
    only once. Upstream ``BasicBlock`` registers its third BatchNorm twice (``bn3`` and
    ``downsample.1``), so the ``downsample.1.*`` names are absent from the file. A missing key
    is accepted only if its tensor is the same storage as a key that was loaded; any other
    missing or unexpected key raises. Returns the sorted list of accepted alias keys.
    """
    result = net.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"unexpected checkpoint keys: {result.unexpected_keys[:5]}")
    own = net.state_dict(keep_vars=True)
    loaded_ptrs = {own[k].data_ptr() for k in state if k in own}
    bad = [k for k in result.missing_keys if own[k].data_ptr() not in loaded_ptrs]
    if bad:
        raise RuntimeError(f"checkpoint does not cover: {bad[:5]}")
    return sorted(result.missing_keys)


class SeaRaft:
    """SEA-RAFT inference on pairs of uint8 RGB images."""

    def __init__(self, weights: PathLike, eval_cfg: PathLike, device: str = "cuda",
                 expected_sha256: Optional[str] = None):
        import torch
        from safetensors.torch import load_file

        self.weights = Path(weights)
        self.eval_cfg = Path(eval_cfg)
        self.weights_sha256 = sha256_file(self.weights)
        if expected_sha256 is not None and self.weights_sha256 != expected_sha256:
            raise RuntimeError(f"{self.weights}: SHA256 {self.weights_sha256} != expected "
                               f"{expected_sha256}")
        self.args = load_eval_config(self.eval_cfg)
        if getattr(self.args, "scale", 0) != 0:
            raise ValueError("only scale = 0 (native resolution) is supported")
        sr_raft, sr_extractor = _import_upstream()

        class _NoDownloadFPN(sr_extractor.ResNetFPN):
            def __init__(self, *a, init_weight=False, **k):  # noqa: ARG002
                super().__init__(*a, init_weight=False, **k)

        with mock.patch.object(sr_raft, "ResNetFPN", _NoDownloadFPN):
            net = sr_raft.RAFT(self.args)
        state = load_file(str(self.weights), device="cpu")
        self.aliased_keys = load_state_dict_checked(net, state)
        self.n_tensors = len(state)
        self.device = torch.device(device)
        self.net = net.eval().to(self.device)
        self.iters = int(self.args.iters)
        self._torch = torch

    def _to_tensor(self, images: Sequence[np.ndarray]):
        arr = []
        for img in images:
            if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
                raise ValueError("expected uint8 RGB images (H, W, 3)")
            arr.append(img)
        x = np.stack(arr, 0).astype(np.float32)  # [0, 255], as upstream custom.py
        return self._torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(self.device)

    def __call__(self, images1: Sequence[np.ndarray],
                 images2: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Flow and info for pairs ``(images1[i] -> images2[i])``; (N, H, W, 2), (N, H, W, 4)."""
        if len(images1) != len(images2) or not images1:
            raise ValueError("need the same, non-zero number of images in both lists")
        shape = images1[0].shape
        if any(i.shape != shape for i in list(images1) + list(images2)):
            raise ValueError("all images of a call must have the same shape")
        with self._torch.inference_mode():
            x1 = self._to_tensor(images1)
            x2 = self._to_tensor(images2)
            out = self.net(x1, x2, iters=self.iters, test_mode=True)
            flow = out["flow"][-1].permute(0, 2, 3, 1).float().cpu().numpy()
            info = out["info"][-1].permute(0, 2, 3, 1).float().cpu().numpy()
        if flow.shape[1:3] != shape[:2] or info.shape[1:3] != shape[:2]:
            raise RuntimeError(f"output shape {flow.shape} does not match input {shape}")
        return np.ascontiguousarray(flow, np.float32), np.ascontiguousarray(info, np.float32)

    def describe(self) -> Dict[str, object]:
        """Settings for the manifest."""
        return {"weights": str(self.weights), "weights_sha256": self.weights_sha256,
                "eval_cfg": str(self.eval_cfg), "eval_cfg_sha256": sha256_file(self.eval_cfg),
                "iters": self.iters, "scale": 0, "n_checkpoint_tensors": self.n_tensors,
                "init_weight_patched": True, "aliased_keys": len(self.aliased_keys)}

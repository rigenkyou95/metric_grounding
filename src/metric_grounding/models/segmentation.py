"""TwinLiteNet++ road / lane segmentation, as in the legacy pipeline.

Port of the legacy segmentation runner (highway_perception_v2/scripts/infer/
test_full_system_video_scale_stable.py, SHA256 1fa46fe5...c8aa):
``load_twinlitenetpp_model`` L446-471, ``preprocess_seg_image`` L481-492,
``logits_to_binary_mask`` L495-517, ``clean_binary_mask`` L520-541,
``build_segmentation_runner`` L581-654.

Two separate checkpoints are run on the same input: the drivable-area checkpoint (output
head 0 -> road) and the lane checkpoint (output head 1 -> lane). Masks are uint8 {0, 255}
at the input image resolution. Every parameter comes from the protocol's ``segmentation``
section. The only intentional change: checkpoints load with ``strict=True`` (the legacy code
used ``strict=False``; both reference checkpoints have no missing or unexpected keys, so
the loaded weights are identical).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from metric_grounding.models.twinlitenet_pp import TwinLiteNetPP

PathLike = Union[str, Path]


def load_twinlitenetpp(weight_path: PathLike, device: torch.device) -> TwinLiteNetPP:
    """Build TwinLiteNet++ and load a checkpoint (plain or DataParallel state dict)."""
    weight_path = Path(weight_path)
    if not weight_path.is_file():
        raise FileNotFoundError(weight_path)
    ckpt = torch.load(weight_path, map_location=device)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    state = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items()}
    model = TwinLiteNetPP()
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


def preprocess(img_bgr: np.ndarray, input_wh: Tuple[int, int]) -> torch.Tensor:
    """BGR uint8 image -> [1, 3, H, W] float32 RGB in [0, 1] (no mean/std normalisation)."""
    in_w, in_h = input_wh
    img = cv2.resize(img_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = np.transpose(img.astype(np.float32) / 255.0, (2, 0, 1))
    return torch.from_numpy(x).unsqueeze(0)


def logits_to_mask(logits: torch.Tensor, out_hw: Tuple[int, int],
                   threshold: float = 0.5) -> np.ndarray:
    """Class-1 probability (softmax for 2 channels, sigmoid for 1), bilinearly upsampled
    (align_corners=False) to ``out_hw``, thresholded with ``>``. Returns uint8 {0, 255}."""
    if logits.dim() != 4:
        raise ValueError(f"logits must be 4-D, got {tuple(logits.shape)}")
    if logits.shape[1] == 2:
        prob = torch.softmax(logits, dim=1)[:, 1:2]
    elif logits.shape[1] == 1:
        prob = torch.sigmoid(logits)
    else:
        raise ValueError(f"unsupported number of channels: {logits.shape[1]}")
    prob = F.interpolate(prob, size=out_hw, mode="bilinear", align_corners=False)
    prob = prob[0, 0].detach().cpu().numpy()
    return (prob > threshold).astype(np.uint8) * 255


def clean_mask(mask: np.ndarray, k_open: int, k_close: int, min_area: int) -> np.ndarray:
    """Elliptical opening, then closing, then drop 8-connected components below
    ``min_area`` pixels. Input any binary encoding; output uint8 {0, 255}."""
    mask = (mask > 0).astype(np.uint8) * 255
    if k_open > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    if k_close > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


class TwinLiteSegmenter:
    """Callable ``(bgr image) -> (road_mask, lane_mask, debug)``."""

    def __init__(self, road_weight: PathLike, lane_weight: PathLike,
                 seg_cfg: Mapping[str, Any], device: str = "cuda"):
        if seg_cfg["preprocess"] != "bgr_to_rgb_div255" \
                or seg_cfg["resize_interpolation"] != "linear" \
                or seg_cfg["prob_upsample"] != "bilinear_align_corners_false":
            raise ValueError("unsupported segmentation pre/post-processing settings")
        self.cfg = dict(seg_cfg)
        self.device = torch.device(device)
        self.model_road = load_twinlitenetpp(road_weight, self.device)
        self.model_lane = load_twinlitenetpp(lane_weight, self.device)
        self.input_wh = (int(seg_cfg["input_w"]), int(seg_cfg["input_h"]))

    @torch.no_grad()
    def __call__(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        h, w = img_bgr.shape[:2]
        x = preprocess(img_bgr, self.input_wh).to(self.device)
        road_logits = self.model_road(x)[self.cfg["road_head_index"]]
        lane_logits = self.model_lane(x)[self.cfg["lane_head_index"]]
        road = logits_to_mask(road_logits, (h, w), self.cfg["da_threshold"])
        lane = logits_to_mask(lane_logits, (h, w), self.cfg["lane_threshold"])
        rc, lc = self.cfg["road_clean"], self.cfg["lane_clean"]
        road = clean_mask(road, rc["open_ksize"], rc["close_ksize"], rc["min_area"])
        lane = clean_mask(lane, lc["open_ksize"], lc["close_ksize"], lc["min_area"])
        return road, lane, {"road_pixels": int((road > 0).sum()),
                            "lane_pixels": int((lane > 0).sum())}


def set_deterministic(seed: int = 0) -> None:
    """Same settings as the reference run (controlled_reproduction.py L37)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

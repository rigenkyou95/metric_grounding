"""MapAnything (Apache 2.0 checkpoint) window wrapper for the Zp pre-check (plan ``docs/z/zp_plan.md`` v2,
Sections 1.2 and 2.2). Environment ``mg-ff3d`` (mapanything 1.1.4 @ b9e220c).

One call runs one window of N views (view 0 = reference = latest frame). Inputs are crops produced by
``geometry/zp_crop.py`` and, for +K, the intrinsics of the crop. Outputs per view (crop resolution):
``depth_z`` (metric camera Z, not masked), ``conf``, ``non_ambiguous_mask``, ``cam2world`` (4x4, OpenCV RDF; the
world frame is the model's, relative poses are taken by the caller), predicted intrinsics; per window the
``metric_scaling_factor``. Pooled features (mean over the patch-token grid; register tokens are separate and not
pooled): encoder output (per view, before the +K ray fusion), multi-view transformer outputs at the configured
intermediate layers (0-based block indices of the 16-block transformer) and the final layer (per view), and the
scale-token feature at the same layers (per window).

Verified on the installed code (mapanything ``utils/geometry.py``
``convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap``): ``pts3d_world = [R(q) | t] @ pts3d_cam``, so
``cam_quats`` (x, y, z, w) / ``cam_trans`` are cam2world; ``get_rays_in_camera_frame`` uses integer pixel centres,
the convention of ``zp_crop.crop_intrinsics``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # uniception IMAGE_NORMALIZATION_DICT["dinov2"]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize_image(rgb: np.ndarray) -> np.ndarray:
    """uint8 (H, W, 3) RGB -> float32 (3, H, W) with the dinov2 normalisation."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected uint8 (H, W, 3) RGB")
    x = rgb.astype(np.float32) / 255.0
    return np.ascontiguousarray(((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))


def pool_map(feat) -> np.ndarray:
    """(B, C, h, w) torch tensor -> (B, C) float32 mean over the grid."""
    return feat.float().mean(dim=(2, 3)).cpu().numpy().astype(np.float32)


def quat_xyzw_trans_to_matrix(q: np.ndarray, t: np.ndarray) -> np.ndarray:
    """MapAnything (x, y, z, w) quaternion + translation -> 4x4 (normalised quaternion)."""
    x, y, z, w = (float(v) for v in np.asarray(q, dtype=np.float64) / np.linalg.norm(q))
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], dtype=np.float64)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(t, dtype=np.float64)
    return T


def git_head(path: Path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


class MapAnythingWindow:
    """Frozen MapAnything; ``run`` returns numpy outputs and pooled features for one window."""

    def __init__(self, weights_dir: Path, hub_dir: Path, intermediate_layers: Sequence[int] = (7, 11),
                 amp_dtype: str = "bf16", memory_efficient: bool = True, minibatch_size: Optional[int] = 1,
                 device: str = "cuda"):
        import torch

        hub_dir = Path(hub_dir)
        expected = (hub_dir / "dinov2_commit.txt").read_text().strip()
        got = git_head(hub_dir / "facebookresearch_dinov2_main")
        if got != expected:
            raise RuntimeError(f"dinov2 hub code at {got}, expected {expected}")
        self.dinov2_commit = got
        torch.hub.set_dir(str(hub_dir))
        os.environ["HF_HUB_OFFLINE"] = "1"
        from mapanything.models import MapAnything

        self.torch = torch
        self.device = device
        self.model = MapAnything.from_pretrained(str(weights_dir)).to(device).eval()
        self.amp_dtype, self.memory_efficient, self.minibatch_size = amp_dtype, memory_efficient, minibatch_size
        cfg = self.model.info_sharing_config["module_args"]
        if list(cfg["indices"]) != list(intermediate_layers):
            raise RuntimeError(f"model intermediate layers {cfg['indices']} != config {list(intermediate_layers)}")
        self.intermediate_layers = list(intermediate_layers)
        self._cap: Dict[str, object] = {}
        orig_encode = self.model._encode_n_views

        def encode_and_capture(views):
            feats, regs = orig_encode(views)
            self._cap["encoder"] = [f.detach() for f in feats]
            return feats, regs

        self.model._encode_n_views = encode_and_capture
        self.model.info_sharing.register_forward_hook(self._hook_info_sharing)

    def _hook_info_sharing(self, module, inputs, output):
        if isinstance(output, tuple):
            final, inter = output
        else:
            final, inter = output, None
        self._cap["final"] = final
        self._cap["inter"] = inter

    def run(self, images: Sequence[np.ndarray], intrinsics: Optional[Sequence[Dict[str, float]]] = None,
            use_multiview_confidence: bool = False, mv_conf_thresh: Optional[Sequence[float]] = (0.02, 0.02)
            ) -> Dict[str, object]:
        """``images``: uint8 RGB crops (same size), view 0 = reference. ``intrinsics``: crop intrinsics (+K) or
        None (-K). ``mv_conf_thresh`` (abs, rel): when set, the multi-view depth-consistency confidence of the
        upstream ``use_multiview_confidence`` path is computed from the same forward pass (same call and inputs as
        ``mapanything.utils.inference.postprocess_model_outputs_for_inference``) and returned as ``mv_conf``, next to
        the learned ``conf``. ``use_multiview_confidence=True`` is the upstream path (it replaces ``conf``); kept
        only to check equality."""
        torch = self.torch
        views = []
        for i, img in enumerate(images):
            v = {"img": torch.from_numpy(normalize_image(img))[None], "data_norm_type": ["dinov2"]}
            if intrinsics is not None:
                k = intrinsics[i]
                K = torch.tensor([[k["fx"], 0.0, k["cx"]], [0.0, k["fy"], k["cy"]], [0.0, 0.0, 1.0]],
                                 dtype=torch.float32)
                v["intrinsics"] = K[None]
            views.append(v)
        self._cap.clear()
        try:
            with torch.no_grad():
                preds = self.model.infer(views, memory_efficient_inference=self.memory_efficient,
                                         minibatch_size=self.minibatch_size, use_amp=True, amp_dtype=self.amp_dtype,
                                         apply_mask=False, mask_edges=False, apply_confidence_mask=False,
                                         use_multiview_confidence=use_multiview_confidence,
                                         ignore_calibration_inputs=intrinsics is None)
                mv = None
                if mv_conf_thresh is not None:
                    from mapanything.utils.multiview_confidence import compute_multiview_depth_confidence
                    mv = compute_multiview_depth_confidence(
                        depth_z=[p["depth_z"] for p in preds], intrinsics=[p["intrinsics"] for p in preds],
                        camera_poses=[p["camera_poses"] for p in preds],
                        depth_assoc_abs_thresh=float(mv_conf_thresh[0]),
                        depth_assoc_rel_thresh=float(mv_conf_thresh[1]),
                        depth_masks=[p["non_ambiguous_mask"] for p in preds])
            out: Dict[str, object] = {
                "depth_z": np.stack([p["depth_z"][0, ..., 0].float().cpu().numpy() for p in preds]),
                "conf": np.stack([p["conf"][0].float().cpu().numpy() for p in preds]),
                "non_ambiguous_mask": np.stack([p["non_ambiguous_mask"][0].cpu().numpy().astype(bool)
                                                for p in preds]),
                "cam2world": np.stack([quat_xyzw_trans_to_matrix(p["cam_quats"][0].float().cpu().numpy(),
                                                                 p["cam_trans"][0].float().cpu().numpy())
                                       for p in preds]),
                "camera_poses": np.stack([p["camera_poses"][0].float().cpu().numpy() for p in preds]),
                "intrinsics_pred": np.stack([p["intrinsics"][0].float().cpu().numpy() for p in preds]),
                "metric_scaling_factor": float(preds[0]["metric_scaling_factor"].float().reshape(-1)[0].cpu()),
            }
            if mv is not None:
                out["mv_conf"] = np.stack([m[0].float().cpu().numpy() for m in mv])
            del preds, mv
            feats: Dict[str, np.ndarray] = {"encoder": np.concatenate([pool_map(f) for f in self._cap["encoder"]])}
            final = self._cap["final"]
            feats["mv_final"] = np.concatenate([pool_map(f) for f in final.features])
            inter: List = list(self._cap["inter"] or [])
            if len(inter) != len(self.intermediate_layers):
                raise RuntimeError(f"{len(inter)} intermediate outputs, expected {len(self.intermediate_layers)}")
            for layer, o in zip(self.intermediate_layers, inter):
                feats[f"mv_{layer}"] = np.concatenate([pool_map(f) for f in o.features])
                if o.additional_token_features is not None:
                    feats[f"scale_token_{layer}"] = o.additional_token_features[0, :, 0].float().cpu().numpy()
            tok = final.additional_token_features
            if tok is None:
                raise RuntimeError("no scale-token output")
            feats["scale_token"] = tok[0, :, 0].float().cpu().numpy().astype(np.float32)
            out["features"] = feats
            return out
        finally:                                    # drop the captured GPU tensors as soon as they are pooled
            self._cap.clear()

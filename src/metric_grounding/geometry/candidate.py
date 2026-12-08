"""Frame-level legacy geometry scale candidate.

Reproduces the legacy KITTI candidate ("m1" in the legacy result files). Chains support sampling -> Camera-Z anchors -> single-scale alignment for one frame, with
every parameter taken from the frozen protocol (configs/protocols/iet_kitti_v1.yaml).
Inputs are the road/lane masks, the raw DA V2 output and the camera intrinsics only:
this module never sees LiDAR or any evaluation output.

The output row has the same fields as the Phase 0 reference
(reproducibility_verified/{seq}/candidate_per_frame.csv).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

from metric_grounding.geometry.alignment import (estimate_scale_candidate, iqr_keep_mask,
                                                 rel_from_raw)
from metric_grounding.geometry.anchors import estimate_geometry_anchors
from metric_grounding.geometry.support import sample_support_points

CANDIDATE_FIELDS = ("frame", "s_geo", "candidate_valid", "reason", "sample_points",
                    "geo_points", "ratio_raw", "ratio_filt", "z_min", "z_med", "z_max")


def _check_protocol(protocol: Mapping[str, Any]) -> None:
    """Refuse protocol settings this implementation does not support."""
    sup, geo, ali = protocol["support_sampling"], protocol["geometry"], protocol["alignment"]
    if sup["weighting"] != "none":
        raise ValueError("only unweighted support sampling is implemented")
    if geo["projection"] != "camera_z" or geo["y_margin_filter"]:
        raise ValueError("only camera_z projection without y-margin filter is implemented")
    if ali["rel_transform"] != "inverse" or ali["estimator"] != "median":
        raise ValueError("only inverse relative depth with a median estimator is implemented")
    if list(ali["min_ratios_checked"]) != ["before_iqr", "after_iqr"]:
        raise ValueError("min_ratios must be checked before and after the IQR filter")


def compute_frame_candidate(frame: str,
                            road_mask: np.ndarray,
                            lane_mask: np.ndarray,
                            raw: np.ndarray,
                            intrinsics: Mapping[str, float],
                            protocol: Mapping[str, Any]) -> Dict[str, Any]:
    """Scale candidate of one frame. ``s_geo`` and the z statistics are None when absent."""
    _check_protocol(protocol)
    sup, geo, ali, cam = (protocol["support_sampling"], protocol["geometry"],
                          protocol["alignment"], protocol["camera"])
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or road_mask.shape != raw.shape or lane_mask.shape != raw.shape:
        raise ValueError(f"shape mismatch: road {road_mask.shape}, lane {lane_mask.shape}, "
                         f"raw {raw.shape}")
    h, w = raw.shape

    points, _ = sample_support_points(
        road_mask, lane_mask,
        y_ratio0=sup["y_ratio0"], center_width_ratio=sup["center_width_ratio"],
        step_y_px=sup["step_y_px"], step_x_px=sup["step_x_px"],
        min_row_width_px=sup["min_row_width_px"],
        min_lane_pixels_for_center=sup["min_lane_pixels_for_center"])
    anchors_xy, z_geo, gdbg = estimate_geometry_anchors(
        points, fy=intrinsics["fy"], cy=intrinsics["cy"],
        cam_height=cam["cam_height_m"], pitch_deg=cam["pitch_deg"], img_h=h, img_w=w,
        anchor_min_m=geo["anchor_min_m"], anchor_max_m=geo["anchor_max_m"],
        min_theta_deg=geo["min_theta_deg"],
        z_sanity_min_exclusive_m=geo["z_sanity_min_exclusive_m"],
        z_sanity_max_inclusive_m=geo["z_sanity_max_inclusive_m"])
    rel = rel_from_raw(raw, raw_clip_min=ali["raw_clip_min"])
    scale, fit = estimate_scale_candidate(
        anchors_xy, z_geo, rel, min_ratios=ali["min_ratios"], iqr_k=ali["iqr_k"],
        ratio_eps=ali["ratio_eps"], iqr_degenerate_threshold=ali["iqr_degenerate_threshold"])

    return {
        "frame": frame,
        "s_geo": scale,
        "candidate_valid": int(scale is not None),
        "reason": fit["reason"],
        "sample_points": int(len(points)),
        "geo_points": int(len(anchors_xy)),
        "ratio_raw": int(fit.get("n_raw", 0)),
        "ratio_filt": int(fit.get("n_filt", 0)),
        "z_min": gdbg.get("z_min"),
        "z_med": gdbg.get("z_med"),
        "z_max": gdbg.get("z_max"),
    }


ANCHOR_FIELDS = ("frame", "x", "y", "z_geo", "raw", "rel", "ratio", "ratio_valid", "retained")


def compute_frame_candidate_with_anchors(frame: str,
                                         road_mask: np.ndarray,
                                         lane_mask: np.ndarray,
                                         raw: np.ndarray,
                                         intrinsics: Mapping[str, float],
                                         protocol: Mapping[str, Any]
                                         ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """``compute_frame_candidate`` plus one row per geometry anchor (E1-5, H2/H3).

    The frame row is produced by ``compute_frame_candidate`` unchanged. Per anchor: pixel
    ``(x, y)``, ``z_geo``, the raw DA V2 value and ``rel = 1 / clip(raw)`` at the pixel, the
    ratio ``z_geo / (rel + eps)``, ``ratio_valid`` (passed the estimator's finite / eps check)
    and ``retained`` (kept by the IQR filter). For a valid frame, the median of the retained
    ratios is checked to equal ``s_geo`` exactly.
    """
    row = compute_frame_candidate(frame, road_mask, lane_mask, raw, intrinsics, protocol)
    sup, geo, ali, cam = (protocol["support_sampling"], protocol["geometry"],
                          protocol["alignment"], protocol["camera"])
    raw = np.asarray(raw, dtype=np.float32)
    h, w = raw.shape
    points, _ = sample_support_points(
        road_mask, lane_mask,
        y_ratio0=sup["y_ratio0"], center_width_ratio=sup["center_width_ratio"],
        step_y_px=sup["step_y_px"], step_x_px=sup["step_x_px"],
        min_row_width_px=sup["min_row_width_px"],
        min_lane_pixels_for_center=sup["min_lane_pixels_for_center"])
    anchors_xy, z_geo, _ = estimate_geometry_anchors(
        points, fy=intrinsics["fy"], cy=intrinsics["cy"],
        cam_height=cam["cam_height_m"], pitch_deg=cam["pitch_deg"], img_h=h, img_w=w,
        anchor_min_m=geo["anchor_min_m"], anchor_max_m=geo["anchor_max_m"],
        min_theta_deg=geo["min_theta_deg"],
        z_sanity_min_exclusive_m=geo["z_sanity_min_exclusive_m"],
        z_sanity_max_inclusive_m=geo["z_sanity_max_inclusive_m"])
    rel = rel_from_raw(raw, raw_clip_min=ali["raw_clip_min"])
    eps = ali["ratio_eps"]

    anchors, ratios = [], []
    for (x, y), zg in zip(anchors_xy, z_geo):
        x, y = int(x), int(y)
        inside = 0 <= x < w and 0 <= y < h
        d = float(rel[y, x]) if inside else float("nan")
        ok = inside and np.isfinite(d) and d > eps
        ratio = float(zg) / (d + eps) if ok else None
        if ok:
            ratios.append(ratio)
        anchors.append({"frame": frame, "x": x, "y": y, "z_geo": float(zg),
                        "raw": float(raw[y, x]) if inside else None,
                        "rel": d if inside else None, "ratio": ratio,
                        "ratio_valid": int(ok), "retained": 0})
    if len(ratios) >= ali["min_ratios"]:  # the estimator applies the IQR filter only then
        keep = iqr_keep_mask(np.array(ratios, dtype=np.float32), k=ali["iqr_k"],
                             degenerate_threshold=ali["iqr_degenerate_threshold"])
        it = iter(keep)
        for a in anchors:
            if a["ratio_valid"]:
                a["retained"] = int(next(it))
    if row["candidate_valid"]:
        kept = np.array([a["ratio"] for a in anchors if a["retained"]], dtype=np.float32)
        if float(np.median(kept)) != row["s_geo"]:
            raise RuntimeError(f"{frame}: anchor rows do not reproduce s_geo")
    return row, anchors

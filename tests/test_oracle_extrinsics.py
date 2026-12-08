import numpy as np
import pytest

from metric_grounding.eval.oracle_extrinsics import fit_road_extrinsics
from metric_grounding.geometry.anchors import camera_z_depth


@pytest.mark.parametrize("H,pitch", [(1.65, 0.0), (1.72, 0.8), (1.58, -0.6)])
def test_recovers_height_and_pitch(H, pitch):
    fy, cy = 721.5377, 172.854
    ys = np.arange(200.0, 370.0, 2.0)
    z = np.array([camera_z_depth(y, fy, cy, H, np.deg2rad(pitch))[0] for y in ys])
    keep = np.isfinite(z) & (z > 0)
    out = fit_road_extrinsics(ys[keep], z[keep], fy, cy)
    assert out["H"] == pytest.approx(H, abs=1e-9)
    assert out["pitch_deg"] == pytest.approx(pitch, abs=1e-7)


def test_per_point_intrinsics_and_too_few():
    ys = np.arange(200.0, 360.0, 4.0)
    fy = np.where(ys < 280, 720.0, 707.0)
    cy = np.where(ys < 280, 172.0, 185.0)
    z = np.array([camera_z_depth(y, f, c, 1.7, np.deg2rad(0.3))[0]
                  for y, f, c in zip(ys, fy, cy)])
    out = fit_road_extrinsics(ys, z, fy, cy)
    assert out["H"] == pytest.approx(1.7, abs=1e-9)
    assert fit_road_extrinsics(ys[:5], z[:5], fy[:5], cy[:5]) is None

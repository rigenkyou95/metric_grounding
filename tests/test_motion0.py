"""motion0 (D-A38): synthetic tests of the rotation estimate, the plane sweep, the labels and the causality rule."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from metric_grounding.geometry import motion_rotation as mr  # noqa: E402
from metric_grounding.geometry import motion_sweep as ms  # noqa: E402

INTR = {"fx": 2180.0, "fy": 2180.0, "cx": 968.0, "cy": 608.0}
H, W = 1216, 1936
Z = 100.0
OFFS = [5, 7, 10, 15, 20, 25, 30]
ROWS = {"oracle_t_3s": [0, 2, 3, 4, 5, 6], "oracle_t_pair_3s": [6]}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SWEEP = dict(z_range=[10.0, 1000.0], step_px=0.5, min_valid_share=0.5, second_gap_px=3.0)


def scene(yaw_deg=0.0):
    """A textured plane at z = 100 m seen from the reference camera and from seven past cameras (33 m driven in 3 s)."""
    rng = np.random.default_rng(0)
    tex = gaussian_filter(rng.standard_normal((1400, 2200)), 1.6) + 0.7 * gaussian_filter(rng.standard_normal((1400, 2200)), 5) * 3
    tex = 128 + 40 * tex / tex.std()
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)

    def render(R, c):
        d = np.stack([(u - INTR["cx"]) / INTR["fx"], (v - INTR["cy"]) / INTR["fy"], np.ones_like(u)], -1) @ R.T
        s = (Z - c[2]) / d[..., 2]
        X, Y = c[0] + s * d[..., 0], c[1] + s * d[..., 1]
        # texture pitch: one reference pixel at 100 m; mirrored outside
        return map_coordinates(tex, [Y / Z * INTR["fy"] + 700, X / Z * INTR["fx"] + 1100], order=1, mode="mirror").astype(np.float32)

    Rs = np.stack([Rotation.from_euler("y", yaw_deg * o / 30, degrees=True).as_matrix() for o in OFFS])
    cs = np.stack([np.array([0.3, 0.05, -33.0]) * o / 30 for o in OFFS])
    return render(np.eye(3), np.zeros(3)), np.stack([render(R, c) for R, c in zip(Rs, cs)]), Rs, cs


@pytest.fixture(scope="module")
def world():
    return scene()


CELLS = np.array([[1351.5, 611.5], [1351.5, 899.5], [587.5, 611.5], [587.5, 299.5], [1500.5, 803.5]])


def sweep(world, R=None, c=None, window=24):
    ref, past, Rs, cs = world
    return ms.sweep_cells(torch.from_numpy(ref).to(DEV), torch.from_numpy(past).to(DEV), CELLS, window, INTR, Rs if R is None else R,
                          cs if c is None else c, ROWS, far=6, max_samples=4_000_000, **SWEEP)


def test_depth_of_a_far_cell(world):
    foe = np.array([INTR["cx"], INTR["cy"]])
    assert (np.linalg.norm(CELLS - foe, axis=1) > 300).all()
    for w in (24, 36):
        out = sweep(world, window=w)
        for k in ("oracle_t_3s|mean", "oracle_t_3s|median", "oracle_t_pair_3s|mean"):
            assert np.abs(out[k]["z"] / Z - 1).max() <= 0.01, (w, k, out[k]["z"])
            assert out[k]["zncc"].min() > 0.8


def test_scaled_translation_scales_depth(world):
    a, b = sweep(world), sweep(world, c=world[3] * 1.1)
    np.testing.assert_allclose(b["oracle_t_3s|mean"]["z"] / a["oracle_t_3s|mean"]["z"], 1.1, rtol=3e-3)


@pytest.mark.parametrize("e_px", [1.0, 2.0])
def test_rotation_error_follows_the_formula(world, e_px):
    """A yaw error of e pixels moves the horizontal cells along their parallax: dz / z = e (z + T)^2 / (r T z)."""
    ref, past, Rs, cs = world
    dR = Rotation.from_euler("y", e_px / INTR["fx"]).as_matrix()
    out = sweep(world, R=np.stack([R @ dR for R in Rs]))["oracle_t_pair_3s|mean"]["z"]
    T = float(np.linalg.norm(cs[6]))
    for i in (0, 2):                                    # cells on the horizontal line through the focus of expansion
        r = abs(CELLS[i, 0] - (cs[6][0] / cs[6][2] * INTR["fx"] + INTR["cx"]))
        want = e_px * (Z + T) ** 2 / (r * T * Z)
        assert abs(abs(out[i] / Z - 1) / want - 1) < 0.25, (i, out[i], want)
    assert (out[0] / Z - 1) * (out[2] / Z - 1) < 0      # opposite signs on the two sides


def test_step_is_at_most_half_a_pixel():
    c = np.array([0.3, 0.0, -33.0])
    n = ms.hypothesis_counts(CELLS, INTR, np.eye(3), c, SWEEP["z_range"], 0.5, (W, H), 24)
    T = np.linalg.norm(c)
    for cell, k in zip(CELLS, n):
        w = np.linspace(10 / (10 + T), 1000 / (1000 + T), k)
        z = T * w / (1 - w)
        X = z[:, None] * np.array([(cell[0] - 968) / 2180, (cell[1] - 608) / 2180, 1]) - c
        step = np.linalg.norm(np.diff(X[:, :2] / X[:, 2:] * 2180, axis=0), axis=1)
        assert step.max() <= 0.505


def synthetic_tracks(n=600, noise=0.3, seed=1):
    rng = np.random.default_rng(seed)
    X = np.stack([rng.uniform(-40, 40, n), rng.uniform(-6, 2, n), rng.uniform(12, 200, n)], 1)
    R = Rotation.from_euler("yxz", [6.0, 0.4, -0.3], degrees=True).as_matrix()
    c = np.array([1.7, 0.1, -32.9])
    Xp = (X - c) @ R
    K = lambda A: A[:, :2] / A[:, 2:] * 2180 + np.array([968, 608])      # noqa: E731
    p, q = K(X), K(Xp)
    q += rng.normal(0, noise, q.shape)
    q[: n // 5] += rng.uniform(-40, 40, (n // 5, 2))                    # 20 % outliers
    return p, q, R, c


@pytest.mark.parametrize("mode", ["rot3", "rot5"])
def test_rotation_recovered_with_outliers(mode):
    p, q, R, c = synthetic_tracks()
    r = mr.estimate_rotation(p, q, INTR, c, mode, 0.5, 1.0, 60)
    assert mr.rotation_angle_deg(r["R"], R) < 0.02
    assert abs(np.linalg.norm(r["c"]) - np.linalg.norm(c)) < 1e-9
    assert r["inlier_rate"] > 0.7 and r["half_diff_deg"] < 0.05
    if mode == "rot5":
        assert np.degrees(np.arccos(r["c"] @ c / np.linalg.norm(c) ** 2)) < 0.3


def test_rot5_uses_only_the_length():
    p, q, R, c = synthetic_tracks()
    a = mr.estimate_rotation(p, q, INTR, c, "rot5", 0.5, 1.0, 60)
    b = mr.estimate_rotation(p, q, INTR, np.array([np.linalg.norm(c), 0, 0]), "rot5", 0.5, 1.0, 60)
    np.testing.assert_array_equal(a["R"], b["R"])


def test_too_few_tracks():
    p, q, R, c = synthetic_tracks(40)
    assert mr.estimate_rotation(p, q, INTR, c, "rot3", 0.5, 1.0, 60)["R"] is None


def test_alignment_recovers_scale_and_shift(world):
    ref, past, Rs, cs = world
    p = np.stack(np.meshgrid(np.arange(500, 1500, 120.0), np.arange(300, 950, 120.0)), -1).reshape(-1, 2)
    X = np.concatenate([(p - [968, 608]) / 2180 * Z, np.full((len(p), 1), Z)], 1) - cs[6]
    q = X[:, :2] / X[:, 2:] * 2180 + [968, 608]
    rng = np.random.default_rng(0)
    pos, ok, s = mr.align_to_reference(ref, past[6], p, q + rng.uniform(-1, 1, q.shape), 10, 20, 0.8, 6.0, np.full(len(p), 0.85))
    assert ok.mean() > 0.9
    assert np.median(np.linalg.norm(pos - q, axis=1)[ok]) < 0.1
    assert abs(np.median(s[ok]) - Z / (Z + 33)) < 0.01


def test_future_images_do_not_matter(world):
    """The window estimate only asks for frames up to the reference frame, and frames after it cannot change it."""
    import run_motion0_estimate as est
    from metric_grounding.utils.config import load_yaml

    ref, past, Rs, cs = world
    C = load_yaml(REPO / "configs" / "experiments" / "motion0_v1.yaml")
    frames = {30: ref}
    chain = scene_chain()
    frames.update(chain)
    asked = []

    def run(fr):
        def get(rank):
            asked.append(rank)
            return fr[rank]
        trans = {o: np.array([0.3, 0.05, -33.0]) * o / 30 for o in OFFS}
        tr = est.track_window(get, 30, C, DEV)
        rot = est.window_rotations(tr, trans, INTR, "rot3", C)
        return est.sweep_window(get, 30, CELLS, 24, INTR, {o: (r["R"], r["c"]) for o, r in rot.items()}, C, DEV)

    # the same inputs must give the same bits, so only the changed future frames could make a difference
    a = run({**frames, 31: np.zeros((H, W), np.uint8)})
    b = run({**frames, 31: np.full((H, W), 200, np.uint8), 40: ref[::-1]})
    assert max(asked) <= 30
    for k in a:
        for f in a[k]:
            np.testing.assert_array_equal(a[k][f], b[k][f])


def scene_chain():
    """uint8 frames of ranks 0-30 for the entry-point test (small motion between frames)."""
    ref, _, _, _ = scene()
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    out = {30: np.clip(ref, 0, 255).astype(np.uint8)}
    for k in range(1, 31):
        T = 33.0 * k / 30
        s = (Z + T) / Z
        cx, cy = 968 + 2180 * -0.3 * k / 30 / Z, 608 + 2180 * -0.05 * k / 30 / Z
        x, y = (u - 968) * s + 968 + 2180 * 0.3 * k / 30 / Z, (v - 608) * s + 608 + 2180 * 0.05 * k / 30 / Z
        out[30 - k] = np.clip(map_coordinates(ref, [y, x], order=1, mode="mirror"), 0, 255).astype(np.uint8)
    return out


# ---- evaluation side -------------------------------------------------------------------------------------------------

def test_cells_and_groups():
    from metric_grounding.eval import motion0 as m0

    shape = (48, 72)
    road = np.zeros(shape, bool)
    road[30, 5] = True
    pts = [(1, 1, 100), (2, 2, 101), (3, 3, 102),            # good cell (0, 0)
           (1, 30, 100), (2, 31, 130), (3, 32, 160),         # spread too large
           (30, 5, 50), (31, 6, 50), (32, 7, 50),            # touches the road
           (30, 60, 50), (31, 61, 50)]                       # two points only
    idx = np.array([v * 72 + u for v, u, _ in pts])
    rows, mem = m0.cells_from_sparse(idx, np.array([z for *_, z in pts], float), shape, road, 100.0, 36.0, 24, 3, 0.10)
    assert [(r["row"], r["col"], r["z"]) for r in rows] == [(0, 0, 101.0)]
    assert mem[0].tolist() == [0, 1, 2] and rows[0]["lateral"] == pytest.approx(34 / 100 * 101)
    G = {"main": {"z": [80, 200], "lateral": [0, 30]}, "near": {"z": [20, 60], "lateral": [0, 30]}, "far_side": {"z": [80, 200], "lateral": [30, 1e6]}}
    assert [m0.cell_group(z, x, G) for z, x in ((80, 0), (200, 30), (60, 29.9), (70, 0), (20, 30))] == ["main", "far_side", "near", None, None]


def test_errors_and_statistics():
    from metric_grounding.eval import motion0 as m0

    gt = np.array([100.0, 100.0, 100.0])
    assert m0.cell_error(np.array([50.0, 55.0, 90.0]), gt, 2.0) == pytest.approx(0.10)
    assert m0.oracle_near_scale(np.array([5.0, 10.0, 300.0]), np.array([10.0, 20.0, 100.0]), [5, 40]) == pytest.approx(2.0)
    sc = np.array(["a"] * 3 + ["b"] * 3 + ["c"])
    assert m0.scene_stat(sc, np.array([1, 2, 9, 4, 4, 4, 100.0]), 3) == (3.0, 2)
    assert m0.scene_coverage(sc, np.array([1, 1, 1, 0, 0, 0, 1]), 3) == (0.5, 2)


def test_static_rule():
    from metric_grounding.eval import motion0 as m0

    box = {"lateral": 0.5, "vertical": 1.0, "range": 1.0}
    P = np.array([[100.0, 0, 0]] * 4)
    ret = lambda d: m0.points_have_return(P[:1], np.zeros(3), cKDTree(P[:1] + np.array([d])), box)[0]      # noqa: E731
    assert ret([0.9, 0, 0]) and ret([0, 0.4, 0]) and ret([0, 0, 0.9]) and ret([0.9, 0.4, 0.9])
    assert not ret([1.1, 0, 0]) and not ret([0, 0.6, 0]) and not ret([0, 0, 1.1])
    q = np.array([[0.0, 100.0, 0]])                                       # rotated view: range is along y
    assert m0.points_have_return(q, np.zeros(3), cKDTree(q + [[0, 0.9, 0]]), box)[0]
    assert not m0.points_have_return(q, np.zeros(3), cKDTree(q + [[0.9, 0, 0]]), box)[0]
    assert m0.is_static({-10: True, 20: True}, [-20, 20], 2)
    assert not m0.is_static({-10: True, 10: True}, [-20, 20], 2)
    assert not m0.is_static({20: True}, [-20, 20], 2)


def test_selection_rule():
    from run_motion0_eval import select_setting

    T = {"min_coverage": 0.6, "tie_pp": 0.2}
    row = lambda e, c: {"err_pct": e, "coverage_pct": c}      # noqa: E731
    t = [row(5.3, 80), row(5.15, 70), row(5.0, 61), row(3.0, 59)]
    assert select_setting(t, T) is t[1]                        # 5.15 is within 0.2 of 5.0 and earlier; 3.0 lacks coverage
    assert select_setting([row(3.0, 10)], T) is None


def test_row_statistics_use_the_same_cells_for_both_rows():
    from run_motion0_eval import row_stats

    L = {"scene": np.array(["a"] * 4), "err_A": np.array([0.1, 0.1, 0.1, 9.0])}
    s = row_stats(L, np.ones(4, bool), np.array([0.05, 0.05, 0.05, 0.0]), np.array([1, 1, 1, 0], bool), 3)
    assert s["ratio"] == pytest.approx(0.5) and s["coverage_pct"] == 75 and s["covered"] == 3

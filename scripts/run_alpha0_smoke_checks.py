"""alpha'-0 smoke checks of plan Section 6.3 (evaluation side; reads reference depth): one summary of
(a) AV2 road masks per mode (road share, F1 validity / fallback), (b) AV2 LiDAR-camera time offsets,
(c) E: token read throughput (sequential and per-frame random reads), (d) vKITTI2 H_cal from object boxes vs a
road-plane fit on the dense reference depth, (e) per-frame timings of every smoke run, plus the regression of the
cached KITTI / DDAD depth against the alpha' pre-check inference.

Usage (mg-ff3d):
    python scripts/run_alpha0_smoke_checks.py --runs outputs/<run> ... [--read-cache outputs/<cache run>]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from metric_grounding.alpha0.common import json_safe, read_csv, setup_log  # noqa: E402
from metric_grounding.utils.config import dump_yaml, load_yaml  # noqa: E402
from metric_grounding.utils.manifest import build_manifest, finalize_manifest, make_run_dir, write_manifest  # noqa: E402


def stats(v):
    v = np.asarray([x for x in v if x == x], dtype=np.float64)
    if not v.size:
        return {}
    return {"n": int(v.size), "mean": float(v.mean()), "p50": float(np.median(v)), "p90": float(np.percentile(v, 90)),
            "max": float(v.max())}


class _Uncached:
    """Windows file opened with FILE_FLAG_NO_BUFFERING: reads bypass the OS file cache (a cold-read measurement)."""

    def __init__(self, path: Path):
        import ctypes
        from ctypes import wintypes
        self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k.CreateFileW.restype = wintypes.HANDLE
        self.k.VirtualAlloc.restype = ctypes.c_void_p
        self.ct, self.wt = ctypes, wintypes
        self.h = self.k.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x20000000, None)   # GENERIC_READ, NO_BUFFERING
        if self.h in (None, wintypes.HANDLE(-1).value):
            raise OSError(ctypes.get_last_error(), f"CreateFileW failed: {path}")
        self.size = path.stat().st_size
        self.cap = 0
        self.buf = None

    def read(self, offset: int, n: int) -> int:
        """Read the 4 KiB-aligned range covering [offset, offset + n); returns the bytes read from disk."""
        a0 = offset // 4096 * 4096
        a1 = min(-(-(offset + n) // 4096) * 4096, -(-self.size // 4096) * 4096)
        need = a1 - a0
        if need > self.cap:
            if self.buf:
                self.k.VirtualFree(self.ct.c_void_p(self.buf), 0, 0x8000)
            self.buf, self.cap = self.k.VirtualAlloc(None, need, 0x3000, 0x04), need
        class OVERLAPPED(self.ct.Structure):
            _fields_ = [("Internal", self.ct.c_size_t), ("InternalHigh", self.ct.c_size_t),
                        ("Offset", self.wt.DWORD), ("OffsetHigh", self.wt.DWORD), ("hEvent", self.wt.HANDLE)]

        ov = OVERLAPPED(0, 0, a0 & 0xFFFFFFFF, a0 >> 32, None)
        got = self.wt.DWORD(0)
        ok = self.k.ReadFile(self.wt.HANDLE(self.h), self.ct.c_void_p(self.buf), need, self.ct.byref(got),
                             self.ct.byref(ov))
        if not ok:
            raise OSError(self.ct.get_last_error(), "ReadFile failed")
        return int(got.value)

    def close(self):
        if self.buf:
            self.k.VirtualFree(self.ct.c_void_p(self.buf), 0, 0x8000)
        self.k.CloseHandle(self.wt.HANDLE(self.h))


def read_throughput(cache: Path, gb: float, seed: int, epoch_gb: float):
    """Cold (cache-bypassing) sequential reads of whole token files and random single-frame reads."""
    files = sorted((cache / "tokens").glob("*.npy"))
    total = sum(f.stat().st_size for f in files)
    out = {"files": len(files), "bytes_total": total, "mode": "FILE_FLAG_NO_BUFFERING"}
    if total < gb * 2 ** 30:
        out["warning"] = f"token files hold {total / 2 ** 30:.2f} GiB < {gb} GiB"
    t0, n = time.perf_counter(), 0
    for f in files:
        u = _Uncached(f)
        off = 0
        while off < u.size:
            n += u.read(off, 64 * 2 ** 20)
            off += 64 * 2 ** 20
        u.close()
    dt = time.perf_counter() - t0
    out["sequential"] = {"bytes": n, "seconds": dt, "gb_per_s": n / dt / 1e9}
    rng = np.random.default_rng(seed)
    jobs = []
    for f in files:
        a = np.load(f, mmap_mode="r")
        hdr, fb = a.offset, int(np.prod(a.shape[1:])) * a.dtype.itemsize
        jobs += [(f, hdr + j * fb, fb) for j in range(a.shape[0])]
        del a
    order = rng.permutation(len(jobs))
    t0, n = time.perf_counter(), 0
    handles = {}
    for i in order:
        f, off, fb = jobs[i]
        if f not in handles:
            handles[f] = _Uncached(f)
        n += handles[f].read(off, fb)
    for u in handles.values():
        u.close()
    dt = time.perf_counter() - t0
    out["random_frames"] = {"frames": len(jobs), "bytes": n, "seconds": dt, "gb_per_s": n / dt / 1e9}
    out["epoch_seconds_at_random_rate"] = {f"{epoch_gb:.0f}_gb": epoch_gb * 1e9 / (n / dt)}
    return out


def depth_regression(cache: Path, C):
    cfg = load_yaml(cache / "config.yaml")
    rig = cfg["rig"]
    infer = REPO / C["rigs"][rig]["alpha_pre_infer"]
    res = []
    for g in cfg["groups"]:
        with np.load(cache / "maps" / f"{g}.npz") as z:
            D, keys = z["depth_z"].astype(np.float32), [str(x) for x in z["frame"]]
        for j, k in enumerate(keys):
            with np.load(infer / "frames" / g / f"{k}.npz") as z:
                d0 = z["depth_z"].astype(np.float32)
            res.append(float(np.nanmax(np.abs(D[j] - d0))))
    return {"rig": rig, "frames": len(res), "max_abs_diff_m": max(res) if res else None,
            "identical_frames": int(sum(r == 0.0 for r in res))}


def vkitti_hcal(frames_run: Path, masks_run: Path, paths, C, step=20):
    from metric_grounding.data import vkitti2 as vk
    from metric_grounding.eval import x0_eval as xe
    from metric_grounding.verify import x0_corridor as xc
    rows = read_csv(frames_run / "frames_vkitti2.csv")
    root = Path(paths["vkitti2_root"])
    out = {}
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g][::step]
        cs = []
        for r in rs:
            sc, var = g.split("_", 1)
            depth = vk.load_depth(vk.depth_path(root, sc, var, int(r["frame"])))
            with np.load(masks_run / "masks" / g / f"{r['frame']}.npz") as z:
                h, w = (int(x) for x in z["shape"])
                road = np.unpackbits(z["road_bits"], count=h * w).astype(bool).reshape(h, w)
            intr = {k: float(r[k]) for k in ("fx", "fy", "cx", "cy")}
            X, rr, cc = xc.backproject(np.where(road, depth, np.nan), intr)
            n = np.array([float(r["fb_nx"]), float(r["fb_ny"]), float(r["fb_nz"])])
            pl = xe.lidar_road_plane(X[::7], (n, float(r["fb_c"])), 0, f"{g}/{r['frame']}", 1000, (3.0, 40.0),
                                     5.0, 0.5, 50)
            if pl["source"] == "lidar":
                cs.append(pl["c"])
        out[g] = {"h_objects_m": float(rs[0]["h_cal"]), "h_depth_plane_median_m": float(np.median(cs)) if cs else None,
                  "h_depth_plane_iqr_m": float(np.subtract(*np.percentile(cs, [75, 25]))) if cs else None,
                  "frames": len(cs), "abs_diff_m": abs(float(np.median(cs)) - float(rs[0]["h_cal"])) if cs else None}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--read-cache", default=None)
    ap.add_argument("--epoch-gb", type=float, default=100.0, help="token bytes read per epoch, for the estimate")
    a = ap.parse_args()
    C = load_yaml(REPO / "configs/experiments/alpha0_v1.yaml")
    paths = load_yaml(REPO / "configs" / "paths.yaml")
    runs = [(REPO / r).resolve() for r in a.runs]
    run_dir = make_run_dir(REPO / paths["outputs_root"], "alpha0_smoke_checks")
    log = setup_log(run_dir, "alpha0_smoke_checks")
    dump_yaml({"runs": [str(r) for r in runs], "read_cache": a.read_cache}, run_dir / "config.yaml")
    manifest = build_manifest(run_name="alpha0_smoke_checks", argv=sys.argv, config={"runs": a.runs}, repo_root=REPO)
    S, status = {"runs": {}}, "failed"
    try:
        by_stage = {}
        for r in runs:
            cfg = load_yaml(r / "config.yaml")
            st = cfg["stage"]
            by_stage.setdefault(st, []).append((r, cfg))
            man = json.loads((r / "manifest.json").read_text(encoding="utf-8"))
            S["runs"][r.name] = {"stage": st, "rig": cfg.get("rig", ""), "status": man["status"],
                                 "wall_seconds": man.get("extra", {}).get("wall_seconds"), "dirty": man.get("git", {}).get("dirty")}
        for r, cfg in by_stage.get("alpha0_frames", []):
            S["b_time_offsets"] = json.loads((r / "summary.json").read_text(encoding="utf-8"))
        for r, cfg in by_stage.get("alpha0_masks", []):
            pf = read_csv(r / "per_frame.csv")
            S.setdefault("a_masks", {})[f"{cfg['rig']}_{cfg['mode']}"] = {
                "road_frac": stats(float(x["road_frac"]) for x in pf), "seconds": stats(float(x["seconds"]) for x in pf),
                "no_road_frames": int(sum(float(x["road_frac"]) == 0 for x in pf))}
        for r, cfg in by_stage.get("alpha0_cache", []):
            pf = read_csv(r / "frames.csv")
            S.setdefault("e_timing", {})[f"cache_{cfg['rig']}"] = {
                k: stats(float(x[k]) for x in pf) for k in ("seconds_load", "seconds_gpu", "seconds_total", "peak_mem_gb")}
            if cfg["rig"] in ("kitti", "ddad"):
                S.setdefault("depth_regression", {})[cfg["rig"]] = depth_regression(r, C)
            S.setdefault("cache_bytes_per_frame", {})[cfg["rig"]] = sum(
                f.stat().st_size for f in (r / "tokens").glob("*.npy")) / max(1, len(pf))
        for r, cfg in by_stage.get("alpha0_features", []):
            pf = read_csv(r / "features_per_frame.csv")
            mode = load_yaml(Path(cfg["masks_run"]) / "config.yaml")["mode"] if cfg.get("masks_run") else ""
            key = f"{cfg['rig']}{'_' + mode if mode else ''}"
            S.setdefault("e_timing", {})[f"features_{key}"] = {"seconds": stats(float(x["seconds"]) for x in pf)}
            S.setdefault("a_f1", {})[key] = {
                "frames": len(pf), "f1_valid_share": float(np.mean([int(x["f1_valid"]) for x in pf])),
                "empty_share": float(np.mean([int(x["empty"]) for x in pf])),
                "h_ratio": stats(float(x["h_ratio"]) for x in pf if x["h_ratio"] not in ("", "nan")),
                "f1_reasons": {k: sum(x["f1_reason"] == k for x in pf) for k in sorted({x["f1_reason"] for x in pf})}}
        for r, cfg in by_stage.get("alpha0_labels", []):
            pf = read_csv(r / "labels_per_frame.csv")
            ok = [x for x in pf if x.get("status") == "ok"]
            S.setdefault("e_timing", {})[f"labels_{cfg['rig']}"] = {"seconds": stats(float(x["seconds"]) for x in ok)}
            d = {"frames": len(pf), "ok": len(ok), "obstacle_share": float(np.mean([int(x["obstacle"]) for x in ok])) if ok else None,
                 "plane_source": {k: sum(x["plane_source"] == k for x in ok) for k in sorted({x["plane_source"] for x in ok})}}
            prev = [(float(x["d_star_w10"]), float(x["d_star_prev_w10"])) for x in ok if x.get("d_star_prev_w10", "") != ""]
            if prev:
                p = np.array(prev)
                same_nan = np.isnan(p[:, 0]) == np.isnan(p[:, 1])
                both = ~np.isnan(p).any(1)
                d["d_star_vs_alpha_pre"] = {"frames": len(prev), "nan_agree": float(same_nan.mean()),
                                            "max_abs_diff": float(np.abs(p[both, 0] - p[both, 1]).max()) if both.any() else None}
            S.setdefault("labels", {})[cfg["rig"]] = d
        fr = [r for r, c in by_stage.get("alpha0_frames", []) if load_yaml(r / "config.yaml")["vkitti2_groups"]]
        mk = [r for r, c in by_stage.get("alpha0_masks", []) if c["rig"] == "vkitti2"]
        if fr and mk:
            S["d_vkitti_hcal"] = vkitti_hcal(fr[0], mk[0], paths, C)
        for r, cfg in by_stage.get("alpha0_train", []):
            tl = read_csv(r / "training_log.csv")
            S.setdefault("e_timing", {})[f"train_{cfg['target']}"] = [
                {k: x.get(k) for k in ("tag", "epoch", "seconds", "seconds_waiting_io", "train_frames", "train_loss", "val_loss")}
                for x in tl if x.get("tag") != "r_hat"]
        if a.read_cache:
            S["c_read_throughput"] = read_throughput((REPO / a.read_cache).resolve(), float(C["smoke"]["read_throughput_gb"]),
                                                     int(C["seed"]), a.epoch_gb)
        (run_dir / "smoke_summary.json").write_text(json.dumps(json_safe(S), indent=1), encoding="utf-8")
        status = "completed"
    finally:
        write_manifest(run_dir, finalize_manifest(manifest, status))
        log.info("== smoke checks %s: %s", run_dir, status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

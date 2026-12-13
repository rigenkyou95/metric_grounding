"""Tests for the Range-request downloader of selected DDAD tar members (E3-DDAD option C')."""

import io
import tarfile

from metric_grounding.data.ddad_index import build_index
from metric_grounding.data.ddad_ranges import contiguous_runs, fetch_all, missing, select


def _tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        def add(name, data=None):
            ti = tarfile.TarInfo(name)
            if data is None:
                ti.type = tarfile.DIRTYPE
                tf.addfile(ti)
            else:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        add("ddad_train_val")
        add("ddad_train_val/ddad.json", b"{}")
        for s in ("000001", "000002", "000003"):
            add(f"ddad_train_val/{s}/scene_x.json", s.encode() * 50)
            for cam in ("CAMERA_07", "CAMERA_01", "CAMERA_05"):
                add(f"ddad_train_val/{s}/rgb/{cam}")
                for k in range(3):
                    add(f"ddad_train_val/{s}/rgb/{cam}/{k}.png", (s + cam + str(k)).encode() * (100 + 37 * k))
            add(f"ddad_train_val/{s}/point_cloud")
            add(f"ddad_train_val/{s}/point_cloud/LIDAR")
            for k in range(3):
                add(f"ddad_train_val/{s}/point_cloud/LIDAR/{k}.npz", (s + "L" + str(k)).encode() * 300)
            add(f"ddad_train_val/{s}/calibration/c.json", b"cal" + s.encode())
    return buf.getvalue()


class Opener:
    def __init__(self, data, fail_once_after=None):
        self.data, self.fail, self.calls = data, fail_once_after, []

    def __call__(self, start, end):
        self.calls.append((start, end))
        data, fail = self.data[start:end + 1], self.fail
        self.fail = None

        class R:
            pos = 0

            def read(self, n):
                if fail is not None and self.pos >= fail:
                    raise OSError("reset")
                out = data[self.pos:self.pos + n if fail is None else min(self.pos + n, fail)]
                self.pos += len(out)
                return out
        return R()


def _index(data):
    return build_index(lambda: (lambda s, n: data[s:s + n]), len(data), n_chunks=2, workers=1, log=lambda m: None)


def _expected(data, scenes):
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        out = {}
        for m in tf.getmembers():
            p = m.name.split("/")
            if m.isfile() and len(p) > 2 and p[1] in scenes and "CAMERA_07" not in m.name and "CAMERA_05" not in m.name:
                out[m.name] = tf.extractfile(m).read()
        return out


def test_select_and_runs_and_fetch(tmp_path):
    data = _tar()
    entries = _index(data)
    sel = select(entries, {"000001", "000003"})
    exp = _expected(data, {"000001", "000003"})
    assert sorted(e.name for e in sel) == sorted(exp)
    runs = contiguous_runs(sel, entries)
    # per scene: scene json, CAMERA_01, LIDAR + calibration (dirs between are skipped) -> 3 runs
    assert len(runs) == 6
    opener = Opener(data)
    fetch_all(runs, tmp_path, opener, workers=2, log=lambda m: None)
    for name, content in exp.items():
        assert (tmp_path / name).read_bytes() == content
    assert not list(tmp_path.rglob("*.part"))
    n = len(opener.calls)
    fetch_all(runs, tmp_path, opener, workers=2, log=lambda m: None)   # nothing missing -> no request
    assert len(opener.calls) == n


def test_resume_after_failure_fetches_from_first_missing(tmp_path):
    data = _tar()
    entries = _index(data)
    sel = select(entries, {"000002"})
    runs = contiguous_runs(sel, entries)
    lidar_run = max(runs, key=len)
    opener = Opener(data, fail_once_after=3000)
    fetch_all([lidar_run], tmp_path, opener, workers=1, log=lambda m: None, sleep=lambda s: None)
    assert not missing(lidar_run, tmp_path)
    assert len(opener.calls) == 2 and opener.calls[1][0] > opener.calls[0][0]
    exp = _expected(data, {"000002"})
    for e in lidar_run:
        assert (tmp_path / e.name).read_bytes() == exp[e.name]

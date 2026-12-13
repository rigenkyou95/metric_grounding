"""Tests for the resumable filtering DDAD tar streamer (E3-DDAD, D-A21.1)."""

import hashlib
import io
import tarfile

import pytest

from metric_grounding.data.ddad_fetch import (
    iter_members,
    keep_member,
    parse_header,
    run_fetch,
    safe_target,
    skip_member,
)


def _make_tar(files, fmt=tarfile.USTAR_FORMAT):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=fmt) as tf:
        for name, data in files:
            if data is None:
                ti = tarfile.TarInfo(name)
                ti.type = tarfile.DIRTYPE
                tf.addfile(ti)
            else:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


FILES = [
    ("ddad_train_val", None),
    ("ddad_train_val/000020/rgb/CAMERA_07/1.png", b"x" * 1000),
    ("ddad_train_val/000020/rgb/CAMERA_01/1.png", b"a" * 1300),
    ("ddad_train_val/000020/point_cloud/LIDAR/1.npz", b"l" * 5000),
    ("ddad_train_val/000020/calibration/c.json", b"{}"),
    ("ddad_train_val/000020/scene_abc.json", b"{\"s\": 1}"),
    ("ddad_train_val/ddad.json", b"{\"split\": 1}"),
]


def test_keep_member():
    assert keep_member("ddad_train_val/000020/rgb/CAMERA_01/1.png")
    assert keep_member("ddad_train_val/000020/point_cloud/LIDAR/1.npz")
    assert keep_member("ddad_train_val/ddad.json")
    assert not keep_member("ddad_train_val/000020/rgb/CAMERA_05/1.png")
    assert not keep_member("ddad_train_val/000020/rgb/CAMERA_09")


def test_parse_header_checksum_and_end():
    data = _make_tar(FILES[1:2])
    hdr = parse_header(data[:512])
    assert hdr.name == FILES[1][0] and hdr.size == 1000
    bad = bytearray(data[:512])
    bad[0] ^= 1
    with pytest.raises(ValueError):
        parse_header(bytes(bad))
    assert parse_header(b"\0" * 512) is None


def test_iter_members_names_and_long_names():
    long = "ddad_train_val/" + "d" * 120 + "/rgb/CAMERA_01/1.png"
    for fmt in (tarfile.GNU_FORMAT, tarfile.PAX_FORMAT):
        data = _make_tar(FILES + [(long, b"q" * 10)], fmt=fmt)
        names = []
        for m, s in iter_members(io.BytesIO(data), 0):
            names.append(m.name.rstrip("/"))
            skip_member(s, m)
        assert names == [f for f, _ in FILES] + [long]


def test_safe_target(tmp_path):
    assert safe_target(tmp_path, "a/b.png") == tmp_path / "a" / "b.png"
    with pytest.raises(ValueError):
        safe_target(tmp_path, "../x")


class _Flaky:
    """Opener that serves a byte string from an offset and fails once after ``fail_after`` bytes."""

    def __init__(self, data, fail_after=None):
        self.data, self.fail_after, self.calls = data, fail_after, []

    def __call__(self, url, start):
        self.calls.append(start)
        data, fail_after = self.data, self.fail_after
        self.fail_after = None

        class R:
            pos = start
            served = 0

            def read(self, n=-1):
                if fail_after is not None and self.served >= fail_after:
                    raise OSError("connection reset")
                n = len(data) - self.pos if n < 0 else n
                if fail_after is not None:
                    n = min(n, fail_after - self.served)
                out = data[self.pos:self.pos + n]
                self.pos += len(out)
                self.served += len(out)
                return out

        return R()


def _check_output(root):
    for name, data in FILES:
        path = root.joinpath(*name.split("/"))
        if data is None:
            continue
        if keep_member(name):
            assert path.read_bytes() == data
        else:
            assert not path.exists()
    assert not list(root.rglob("*.part"))


def test_run_fetch_uninterrupted_md5(tmp_path, monkeypatch):
    data = _make_tar(FILES)
    state = run_fetch("u", tmp_path / "out", tmp_path / "state.json", lambda m: None, opener=_Flaky(data))
    _check_output(tmp_path / "out")
    seg = state["segments"][0]
    assert len(state["segments"]) == 1
    assert seg["md5_from_start"] == hashlib.md5(data).hexdigest()
    assert seg["bytes_read"] == len(data)
    assert state["kept"] == 5 and state["skipped"] == 1


def test_run_fetch_resumes_after_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("metric_grounding.data.ddad_fetch.time.sleep", lambda s: None)
    data = _make_tar(FILES)
    opener = _Flaky(data, fail_after=3000)          # fails inside the CAMERA_01 member
    state = run_fetch("u", tmp_path / "out", tmp_path / "state.json", lambda m: None, opener=opener)
    _check_output(tmp_path / "out")
    assert len(opener.calls) == 2 and opener.calls[0] == 0
    assert opener.calls[1] > 0 and opener.calls[1] % 512 == 0     # restart at a header boundary
    assert state["done"]
    # a second call with the same state does nothing
    again = run_fetch("u", tmp_path / "out", tmp_path / "state.json", lambda m: None, opener=opener)
    assert again["done"] and len(opener.calls) == 2

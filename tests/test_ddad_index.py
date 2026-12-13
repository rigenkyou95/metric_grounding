"""Tests for the header-only byte index of the DDAD tar (E3-DDAD option C')."""

import io
import tarfile

import pytest

from metric_grounding.data.ddad_index import build_index, find_header, read_index, walk, write_index


def _tar(n_scenes=6, fmt=tarfile.USTAR_FORMAT):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=fmt) as tf:
        for s in range(n_scenes):
            for cam in ("CAMERA_07", "CAMERA_01"):
                for k in range(3):
                    data = bytes([s, k]) * (700 + 300 * k + s)
                    name = f"ddad_train_val/{s:06d}/rgb/{cam}/{k}.png"
                    if fmt != tarfile.USTAR_FORMAT and s == 2:
                        name = f"ddad_train_val/{s:06d}/" + "x" * 110 + f"/{cam}/{k}.png"
                    ti = tarfile.TarInfo(name)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _fetcher(data):
    def fetch(start, length):
        return data[start:start + length]
    return fetch


def _truth(data):
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        return [(m.name, m.offset_data, m.size) for m in tf.getmembers()]


@pytest.mark.parametrize("fmt", [tarfile.USTAR_FORMAT, tarfile.GNU_FORMAT, tarfile.PAX_FORMAT])
@pytest.mark.parametrize("n_chunks", [1, 3, 7])
def test_build_index_matches_tarfile(fmt, n_chunks):
    data = _tar(fmt=fmt)
    entries = build_index(lambda: _fetcher(data), len(data), n_chunks=n_chunks, workers=2, log=lambda m: None)
    assert [(e.name, e.data_offset, e.size) for e in entries] == _truth(data)


def test_find_header_skips_data():
    data = _tar()
    pos = find_header(_fetcher(data), 1, len(data), "ddad_train_val", window=1024)
    assert pos == _truth(data)[1][1] - 512      # second member's header (first is at 0)


def test_walk_stops_at_stop():
    data = _tar()
    truth = _truth(data)
    stop = truth[4][1] - 512
    ents, end, eoa = walk(_fetcher(data), 0, stop)
    assert len(ents) == 4 and end == stop and not eoa


def test_index_roundtrip(tmp_path):
    data = _tar()
    entries = build_index(lambda: _fetcher(data), len(data), n_chunks=2, workers=1, log=lambda m: None)
    write_index(entries, tmp_path / "i.csv")
    assert read_index(tmp_path / "i.csv") == entries

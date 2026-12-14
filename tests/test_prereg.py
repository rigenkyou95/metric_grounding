import subprocess

import pytest

from metric_grounding.utils.hashing import sha256_file
from metric_grounding.utils.prereg import check_preregistration, declared_hashes


def _git(repo, *a):
    subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)


def test_declared_hashes():
    h = "a" * 64
    assert declared_hashes(f"x\nconfig_sha256: {h}  configs/x.yaml\n") == {"configs/x.yaml": h}


def test_gate(tmp_path):
    repo = tmp_path
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "configs").mkdir()
    cfg = repo / "configs" / "c.yaml"
    cfg.write_text("a: 1\n")
    doc = repo / "prereg.md"
    doc.write_text(f"config_sha256: {sha256_file(cfg)}  configs/c.yaml\n")
    with pytest.raises(RuntimeError, match="not committed"):
        check_preregistration(repo, doc, cfg)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "x")
    assert check_preregistration(repo, doc, cfg) == sha256_file(cfg)
    cfg.write_text("a: 2\n")
    with pytest.raises(RuntimeError, match="differs"):
        check_preregistration(repo, doc, cfg)
    _git(repo, "commit", "-qam", "y")
    with pytest.raises(RuntimeError, match="SHA256"):
        check_preregistration(repo, doc, cfg)

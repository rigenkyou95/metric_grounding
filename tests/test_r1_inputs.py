import subprocess

import pytest

from metric_grounding.utils.hashing import sha256_file
from metric_grounding.utils.r1_inputs import gate_test, role_inputs, run_suffix

CFG = {"inputs": {"frames_run": "f", "gt_run": "g", "eval_run": "e_dev", "signals_run": "s_dev",
                  "inference_runs": {"a": "a_dev"}},
       "inputs_test": {"eval_run": "e_test", "signals_run": "s_test", "inference_runs": {"a": "a_test"}}}


def test_role_inputs():
    dev = role_inputs(CFG, "development")
    test = role_inputs(CFG, "test")
    assert dev["eval_run"] == "e_dev" and dev["inference_runs"] == {"a": "a_dev"}
    assert test["eval_run"] == "e_test" and test["signals_run"] == "s_test"
    assert test["inference_runs"] == {"a": "a_test"}
    assert test["frames_run"] == dev["frames_run"] == "f" and test["gt_run"] == "g"
    assert CFG["inputs"]["eval_run"] == "e_dev"          # not modified in place
    with pytest.raises(ValueError):
        role_inputs(CFG, "val")
    with pytest.raises(ValueError, match="not in inputs"):
        role_inputs({"inputs": {}, "inputs_test": {"x": 1}}, "test")
    assert run_suffix("development") == "dev" and run_suffix("test") == "test"


def _git(repo, *a):
    subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)


def test_gate_test(tmp_path):
    repo = tmp_path
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "configs").mkdir()
    (repo / "docs").mkdir()
    cfg_path = repo / "configs" / "r1.yaml"
    cfg_path.write_text("a: 1\n")
    doc = repo / "docs" / "v2.md"
    doc.write_text(f"config_sha256: {sha256_file(cfg_path)}  configs/r1.yaml\n")
    cfg = {"step_e": {"preregistration": "docs/v2.md"}}
    with pytest.raises(RuntimeError, match="not committed"):
        gate_test(repo, cfg, cfg_path)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "x")
    assert gate_test(repo, cfg, cfg_path) == sha256_file(cfg_path)
    (repo / "other.txt").write_text("tracked\n")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-q", "-m", "y")
    (repo / "other.txt").write_text("changed\n")
    with pytest.raises(RuntimeError, match="dirty"):
        gate_test(repo, cfg, cfg_path)

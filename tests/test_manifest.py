import datetime as dt
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from metric_grounding.utils.hashing import sha256_bytes, sha256_lines
from metric_grounding.utils.manifest import (build_manifest, finalize_manifest, git_state,
                                             make_run_dir, write_manifest)

HAVE_GIT = shutil.which("git") is not None


def _git(repo, *args):
    subprocess.run(["git", "-c", f"safe.directory={Path(repo).resolve().as_posix()}",
                    "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                    "-C", str(repo), *args], check=True, capture_output=True)


class TestRunDir(unittest.TestCase):
    def test_name_format_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            now = dt.datetime(2026, 11, 24, 13, 5, 9)
            run = make_run_dir(Path(d) / "outputs", "phase0_l1", now=now)
            self.assertEqual(run.name, "20261124-130509_phase0_l1")
            self.assertTrue(run.is_dir())
            with self.assertRaises(FileExistsError):
                make_run_dir(Path(d) / "outputs", "phase0_l1", now=now)

    def test_invalid_names(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ("", "a b", "../x", "_x", "x/y"):
                with self.assertRaises(ValueError):
                    make_run_dir(d, bad)


@unittest.skipUnless(HAVE_GIT, "git not available")
class TestGitState(unittest.TestCase):
    def test_not_a_repo(self):
        with tempfile.TemporaryDirectory() as d:
            s = git_state(d)
            self.assertIsNone(s["commit"])
            self.assertIsNotNone(s["error"])

    def test_no_commits_then_clean_then_dirty(self):
        with tempfile.TemporaryDirectory() as d:
            _git(d, "init", "-q")
            s = git_state(d)
            self.assertIsNone(s["commit"])
            self.assertEqual(s["error"], "no commits yet")
            (Path(d) / "a.txt").write_text("1", encoding="utf-8")
            _git(d, "add", "a.txt")
            _git(d, "commit", "-q", "-m", "init")
            s = git_state(d)
            self.assertRegex(s["commit"], r"^[0-9a-f]{40}$")
            self.assertFalse(s["dirty"])
            self.assertIsNone(s["error"])
            (Path(d) / "a.txt").write_text("2", encoding="utf-8")
            self.assertTrue(git_state(d)["dirty"])


class TestManifest(unittest.TestCase):
    REQUIRED = {"run_name", "start_time", "end_time", "status", "command_line", "git",
                "config", "checkpoints", "frame_list", "seed", "environment"}
    ENV_REQUIRED = {"python_version", "python_executable", "platform", "numpy", "opencv",
                    "torch", "torch_cuda", "cudnn", "cuda_available", "gpu_name",
                    "nvidia_driver"}

    def test_build_finalize_write(self):
        with tempfile.TemporaryDirectory() as d:
            ckpt = Path(d) / "w.pth"
            ckpt.write_bytes(b"weights")
            m = build_manifest(run_name="t", argv=["run.py", "--x", "1"],
                               config={"a": 1}, repo_root=d,
                               checkpoints={"w": ckpt},
                               frame_list=["0000000000", "0000000001"], seed=0)
            self.assertTrue(self.REQUIRED <= set(m))
            self.assertTrue(self.ENV_REQUIRED <= set(m["environment"]))
            self.assertEqual(m["status"], "running")
            self.assertEqual(m["checkpoints"]["w"]["sha256"], sha256_bytes(b"weights"))
            self.assertEqual(m["checkpoints"]["w"]["bytes"], 7)
            self.assertEqual(m["frame_list"]["count"], 2)
            self.assertEqual(m["frame_list"]["sha256"],
                             sha256_lines(["0000000000", "0000000001"]))
            finalize_manifest(m)
            self.assertEqual(m["status"], "completed")
            self.assertIsNotNone(m["end_time"])
            path = write_manifest(d, m)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["run_name"], "t")
            with self.assertRaises(FileExistsError):
                write_manifest(d, m)

    def test_missing_checkpoint_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                build_manifest(run_name="t", argv=[], config={}, repo_root=d,
                               checkpoints={"w": Path(d) / "missing.pth"})

    def test_nan_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                write_manifest(d, {"x": float("nan")})


if __name__ == "__main__":
    unittest.main()

"""Run directories and manifest.json (CLAUDE.md Section 8).

A result without a manifest is not a result. Run directories are never overwritten.
"""

from __future__ import annotations

import datetime as _dt
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Union

from metric_grounding.utils.hashing import sha256_file, sha256_lines

PathLike = Union[str, Path]

RUN_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
RUN_DIR_TIME_FORMAT = "%Y%m%d-%H%M%S"


def _now() -> _dt.datetime:
    return _dt.datetime.now().astimezone()


def make_run_dir(outputs_root: PathLike, name: str,
                 now: Optional[_dt.datetime] = None) -> Path:
    """Create ``outputs_root/<YYYYMMDD-HHMMSS>_<name>``; fail if it already exists."""
    if not RUN_NAME_PATTERN.match(name):
        raise ValueError(f"invalid run name {name!r}; use letters, digits, '_' or '-'")
    stamp = (now or _now()).strftime(RUN_DIR_TIME_FORMAT)
    run_dir = Path(outputs_root) / f"{stamp}_{name}"
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)  # never reuse or overwrite a run directory
    return run_dir


def _run(cmd: Sequence[str], cwd: Optional[PathLike] = None, timeout: float = 20.0):
    return subprocess.run(list(cmd), cwd=cwd, capture_output=True, text=True,
                          timeout=timeout, encoding="utf-8", errors="replace")


def git_state(repo_root: PathLike) -> Dict[str, Any]:
    """Return {"commit", "dirty", "error"} for ``repo_root``.

    ``commit`` is None when git is unavailable, the path is not a repository, or the
    repository has no commits yet. ``dirty`` is None when it cannot be determined.
    """
    repo_root = Path(repo_root)
    base = ["git", "-c", f"safe.directory={repo_root.resolve().as_posix()}",
            "-C", str(repo_root)]
    state: Dict[str, Any] = {"commit": None, "dirty": None, "error": None}
    try:
        inside = _run(base + ["rev-parse", "--is-inside-work-tree"])
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            state["error"] = "not a git work tree"
            return state
        head = _run(base + ["rev-parse", "--verify", "HEAD"])
        if head.returncode == 0:
            state["commit"] = head.stdout.strip()
        else:
            state["error"] = "no commits yet"
        status = _run(base + ["status", "--porcelain", "--untracked-files=normal"])
        if status.returncode == 0:
            state["dirty"] = bool(status.stdout.strip())
        elif state["error"] is None:
            state["error"] = "git status failed"
    except (OSError, subprocess.SubprocessError) as exc:
        state["error"] = f"git unavailable: {exc}"
    return state


def _optional_import(name: str):
    try:
        return __import__(name)
    except Exception:  # missing or broken optional dependency
        return None


def environment_info() -> Dict[str, Any]:
    """Collect Python / NumPy / OpenCV / PyTorch / CUDA / GPU / driver versions.

    Missing optional packages are recorded as None, never guessed.
    """
    info: Dict[str, Any] = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "platform_release": platform.release(),
        "platform_version": platform.version(),
    }
    np = _optional_import("numpy")
    info["numpy"] = getattr(np, "__version__", None)
    cv2 = _optional_import("cv2")
    info["opencv"] = getattr(cv2, "__version__", None)
    info["opencv_file"] = getattr(cv2, "__file__", None)

    torch = _optional_import("torch")
    info["torch"] = getattr(torch, "__version__", None)
    info["torch_cuda"] = None
    info["cudnn"] = None
    info["cuda_available"] = None
    info["gpu_name"] = None
    info["gpu_total_memory_bytes"] = None
    if torch is not None:
        info["torch_cuda"] = getattr(torch.version, "cuda", None)
        try:
            info["cudnn"] = torch.backends.cudnn.version()
            info["cuda_available"] = bool(torch.cuda.is_available())
            if info["cuda_available"]:
                props = torch.cuda.get_device_properties(0)
                info["gpu_name"] = props.name
                info["gpu_total_memory_bytes"] = int(props.total_memory)
        except Exception as exc:  # record, do not hide
            info["torch_error"] = repr(exc)

    info["nvidia_driver"] = None
    try:
        smi = _run(["nvidia-smi", "--query-gpu=name,driver_version",
                    "--format=csv,noheader"], timeout=20.0)
        if smi.returncode == 0 and smi.stdout.strip():
            info["nvidia_smi"] = smi.stdout.strip()
            info["nvidia_driver"] = smi.stdout.strip().splitlines()[0].split(",")[-1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def build_manifest(*, run_name: str,
                   argv: Sequence[str],
                   config: Mapping[str, Any],
                   repo_root: PathLike,
                   checkpoints: Optional[Mapping[str, PathLike]] = None,
                   frame_list: Optional[Iterable[str]] = None,
                   seed: Optional[int] = None,
                   extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Build the start-of-run manifest. Call :func:`finalize_manifest` at the end."""
    ckpt_records = {}
    for key, path in (checkpoints or {}).items():
        p = Path(path)
        ckpt_records[key] = {"path": str(p), "sha256": sha256_file(p),
                             "bytes": p.stat().st_size}
    frames = list(frame_list) if frame_list is not None else None
    manifest: Dict[str, Any] = {
        "run_name": run_name,
        "start_time": _now().isoformat(timespec="seconds"),
        "end_time": None,
        "status": "running",
        "command_line": list(argv),
        "git": git_state(repo_root),
        "config": dict(config),
        "checkpoints": ckpt_records,
        "frame_list": None if frames is None else {
            "count": len(frames), "sha256": sha256_lines(frames)},
        "seed": seed,
        "environment": environment_info(),
    }
    if extra:
        manifest["extra"] = dict(extra)
    return manifest


def finalize_manifest(manifest: Dict[str, Any], status: str = "completed") -> Dict[str, Any]:
    """Set end time and final status (e.g. "completed" or "failed")."""
    manifest["end_time"] = _now().isoformat(timespec="seconds")
    manifest["status"] = status
    return manifest


def write_manifest(run_dir: PathLike, manifest: Mapping[str, Any],
                   filename: str = "manifest.json") -> Path:
    """Write the manifest as strict JSON (no NaN/inf); refuses to overwrite."""
    path = Path(run_dir) / filename
    text = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)
    with open(path, "x", encoding="utf-8") as f:
        f.write(text + "\n")
    return path

"""Launch the MPI worker (WSL / native / serial fallback) and parse its JSON result."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import config


def win_to_wsl(path: Path) -> str:
    """Convert E:\\A\\x to /mnt/e/A/x for WSL."""
    text = Path(path).resolve().as_posix()
    match = re.match(r"^([A-Za-z]):/(.*)$", text)
    if not match:
        return text
    return f"/mnt/{match.group(1).lower()}/{match.group(2)}"


def _wsl_available() -> bool:
    if os.name != "nt" or not shutil.which("wsl"):
        return False
    try:
        probe = subprocess.run(["wsl", "-e", "true"], capture_output=True, timeout=15)
        return probe.returncode == 0
    except Exception:
        return False


_LAUNCHER_CACHE: str | None = None


def launcher_mode() -> str:
    """Detect the MPI launcher once per process (the WSL probe takes about 0.5 s)."""
    global _LAUNCHER_CACHE
    if _LAUNCHER_CACHE is not None:
        return _LAUNCHER_CACHE
    mode = (config.get("MPI_LAUNCHER", "auto") or "auto").lower()
    if mode == "auto":
        if os.name == "nt":
            mode = "wsl" if _wsl_available() else ("native" if shutil.which("mpiexec") else "serial")
        else:
            mode = "native" if shutil.which("mpiexec") else "serial"
    _LAUNCHER_CACHE = mode
    return mode


def worker_path_string(path: Path) -> str:
    """Path string that the MPI worker can open: WSL path when launched through WSL, else absolute path."""
    path = Path(path).resolve()
    if launcher_mode() == "wsl":
        return win_to_wsl(path)
    return path.as_posix()


def run_mpi_job(job_path: Path, out_path: Path, ranks: int, timeout: int = 600) -> dict:
    """Run the MPI search. Raises RuntimeError if the worker fails."""
    job_path = Path(job_path).resolve()
    out_path = Path(out_path).resolve()
    if out_path.exists():
        out_path.unlink()

    mode = launcher_mode()
    env = dict(os.environ)
    engine_label = mode

    if mode == "wsl":
        root = win_to_wsl(config.ROOT)
        job_wsl = win_to_wsl(job_path)
        out_wsl = win_to_wsl(out_path)
        inner = (f"cd '{root}' && mpiexec -n {int(ranks)} python3 -m vault.mpi_worker "
                 f"--job '{job_wsl}' --out '{out_wsl}'")
        cmd = ["wsl", "-e", "bash", "-lc", inner]
        engine_label = "mpi4py + OpenMPI in WSL via mpiexec"
    elif mode == "native" and shutil.which("mpiexec"):
        cmd = ["mpiexec", "-n", str(int(ranks)), sys.executable, "-m", "vault.mpi_worker",
               "--job", str(job_path), "--out", str(out_path)]
        engine_label = "mpi4py + native mpiexec"
    else:
        env["VAULT_SERIAL"] = "1"
        cmd = [sys.executable, "-m", "vault.mpi_worker", "--job", str(job_path), "--out", str(out_path)]
        engine_label = "serial fallback (MPI runtime not available)"

    try:
        proc = subprocess.run(cmd, cwd=str(config.ROOT), env=env, capture_output=True, text=True,
                              timeout=timeout, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"MPI worker timed out after {timeout}s") from exc
    except FileNotFoundError as exc:
        raise RuntimeError(f"MPI launcher not found: {exc}") from exc

    if proc.returncode != 0 or not out_path.exists():
        detail = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise RuntimeError(f"MPI worker failed (exit {proc.returncode}): {detail}")

    result = json.loads(out_path.read_text(encoding="utf-8"))
    result["launcher"] = engine_label
    result["requested_ranks"] = int(ranks)
    return result

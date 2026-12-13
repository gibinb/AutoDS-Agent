"""Run untrusted (LLM-written) Python code inside a locked-down Docker container.

Safety settings, all of which you tested by hand on your laptop:
  --network none           no internet (code cannot download anything or send data out)
  --memory / --memory-swap hard RAM cap (exit code 137 means it was killed)
  --cpus, --pids-limit     CPU cap and a limit on the number of processes
  --read-only + --tmpfs    the container's own filesystem is read-only, /tmp is small scratch space
  --cap-drop ALL           no special Linux privileges
  data folder              mounted read-only at /data
  output folder            the ONLY writable place the code can keep files (/output)

Known limit: the code runs as root *inside* the container (with all privileges dropped).
Hardening step for later: run as a non-root user.
"""
from __future__ import annotations

import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

DEFAULT_IMAGE = "autods-sandbox:latest"


@dataclass
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    output_dir: Path

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    @property
    def killed(self) -> bool:
        """137 = SIGKILL, which is what an out-of-memory kill looks like."""
        return self.returncode == 137


def docker_available() -> bool:
    try:
        r = subprocess.run(["docker", "info"], capture_output=True, timeout=20)
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def image_exists(image: str = DEFAULT_IMAGE) -> bool:
    try:
        r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=20)
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _truncate(text: str, limit: int) -> str:
    """Keep the start and (mostly) the end, since errors are at the end."""
    if len(text) <= limit:
        return text
    head = limit // 3
    return text[:head] + f"\n...[{len(text) - limit} characters cut]...\n" + text[-(limit - head):]


def _to_text(x) -> str:
    if x is None:
        return ""
    return x.decode("utf-8", errors="replace") if isinstance(x, bytes) else x


def run_code(
    code: str,
    output_dir: Path,
    data_dir: Path | None = None,
    timeout_s: int = 300,
    memory: str = "2g",
    cpus: float = 2.0,
    image: str = DEFAULT_IMAGE,
    max_log_chars: int = 20_000,
) -> SandboxResult:
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    name = f"autods-{uuid.uuid4().hex[:12]}"

    with tempfile.TemporaryDirectory(prefix="autods_work_") as work:
        work_path = Path(work)
        (work_path / "script.py").write_text(code, encoding="utf-8")

        cmd = [
            "docker", "run", "--rm", "--name", name,
            "--network", "none",
            "--memory", memory, "--memory-swap", memory,
            "--cpus", str(cpus),
            "--pids-limit", "256",
            "--read-only", "--tmpfs", "/tmp:rw,size=512m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "-e", "HOME=/tmp", "-e", "MPLCONFIGDIR=/tmp/mpl",
            "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONUNBUFFERED=1",
            "--mount", f"type=bind,source={work_path},target=/work,readonly",
            "--mount", f"type=bind,source={output_dir},target=/output",
        ]
        if data_dir is not None:
            cmd += ["--mount", f"type=bind,source={Path(data_dir).resolve()},target=/data,readonly"]
        cmd += ["-w", "/work", image, "python", "/work/script.py"]

        start = time.monotonic()
        try:
            p = subprocess.run(
                cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout_s
            )
            return SandboxResult(
                p.returncode,
                _truncate(p.stdout, max_log_chars),
                _truncate(p.stderr, max_log_chars),
                False,
                time.monotonic() - start,
                output_dir,
            )
        except subprocess.TimeoutExpired as e:
            # Stopping the docker CLI does not stop the container, so kill it by name.
            subprocess.run(["docker", "kill", name], capture_output=True)
            return SandboxResult(
                -1,
                _truncate(_to_text(e.stdout), max_log_chars),
                _truncate(_to_text(e.stderr) + f"\n[sandbox] timed out after {timeout_s}s", max_log_chars),
                True,
                time.monotonic() - start,
                output_dir,
            )

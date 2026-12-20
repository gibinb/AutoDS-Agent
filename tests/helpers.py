"""Shared helpers for tests that run generated scripts with the local Python (a stand-in for the Docker container)."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def run_python_script(script: str, timeout: int = 300, block=()):
    """Run `script` as a file with the current Python.

    Writing it to a file (instead of `python -c`) avoids Windows command-line length and quoting limits, and
    UTF-8 is forced so output decodes the same on every OS. `block` lists module names to make unimportable,
    for example ("resource",) to imitate a Windows host.
    """
    prefix = "".join(f"import sys as _s; _s.modules[{m!r}] = None\n" for m in block)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "job.py"
        path.write_text(prefix + script, encoding="utf-8")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        return subprocess.run([sys.executable, str(path)], capture_output=True, encoding="utf-8", errors="replace",
                              timeout=timeout, env=env)

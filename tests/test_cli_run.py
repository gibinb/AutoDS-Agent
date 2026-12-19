import functools
import importlib.util
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("lightgbm")

from tools import baseline  # noqa: E402

CLI = Path(__file__).resolve().parents[1] / "scripts" / "cli.py"
spec = importlib.util.spec_from_file_location("autods_cli", CLI)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def local_runner(script, output_dir, data_dir, timeout_s, memory, cpus):
    script = script.replace("'/data/", "'" + str(data_dir).replace("\\", "/") + "/").replace("'/output'", "'" + str(output_dir).replace("\\", "/") + "'")
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    return SimpleNamespace(ok=p.returncode == 0, stdout=p.stdout, stderr=p.stderr, killed=False, timed_out=False,
                           duration_s=time.monotonic() - t0, returncode=p.returncode)


def args(file, **kw):
    base = dict(file=str(file), goal="predict churn", target="churn", drop=None, drop_leaks=False, final=False, seed=0, folds=5,
                holdout=0.2, memory="2g", cpus=2.0, timeout=300, no_mlflow=True)
    base.update(kw)
    return Namespace(**base)


def churn_csv(path, n=600, leak=False):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    y = (x + rng.normal(scale=0.7, size=n) > 0.3).astype(int)
    df = pd.DataFrame({"x": x.round(3), "g": rng.choice(list("abc"), n), "churn": np.where(y == 1, "yes", "no")})
    if leak:
        df["outcome"] = df["churn"]
    df.to_csv(path, index=False)
    return path


def patch(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "run_baseline", functools.partial(baseline.run_baseline, sandbox_runner=local_runner, runs_dir=tmp_path / "runs"))


def test_run_prints_the_baseline_to_beat_and_keeps_the_holdout_locked(tmp_path, monkeypatch, capsys):
    patch(monkeypatch, tmp_path)
    code = cli.cmd_run(args(churn_csv(tmp_path / "c.csv")))
    out = capsys.readouterr().out
    assert code == 0
    assert "BASELINE TO BEAT:" in out and "holdout: not evaluated" in out and "Goal noted" in out
    assert "dummy_majority" in out and "lightgbm" in out and "peak memory" in out


def test_final_flag_prints_the_holdout_line(tmp_path, monkeypatch, capsys):
    patch(monkeypatch, tmp_path)
    assert cli.cmd_run(args(churn_csv(tmp_path / "c.csv"), final=True)) == 0
    out = capsys.readouterr().out
    assert "HOLDOUT (evaluated once, now locked)" in out and "gap vs CV" in out


def test_a_leaking_column_prints_the_suspicious_message_with_the_suspect(tmp_path, monkeypatch, capsys):
    patch(monkeypatch, tmp_path)
    cli.cmd_run(args(churn_csv(tmp_path / "l.csv", leak=True)))
    out = capsys.readouterr().out
    assert "SUSPICIOUS" in out and "['outcome']" in out and "--drop-leaks" in out


def test_failures_return_a_nonzero_exit_code_and_a_clear_message(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "run_baseline", lambda *a, **k: {"ok": False, "error": "Docker is not running. Start Docker Desktop."})
    assert cli.cmd_run(args(churn_csv(tmp_path / "c.csv"))) == 1
    assert "STOPPED: Docker is not running" in capsys.readouterr().out

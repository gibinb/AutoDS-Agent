import json
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("lightgbm")

from agent.state import RunPaths, load_state  # noqa: E402
from tests.helpers import run_python_script  # noqa: E402
from tools import baseline as bl  # noqa: E402
from tools.make_split import HoldoutAlreadyUsed, assert_holdout_unused, load_split  # noqa: E402


def churn_csv(path, n=700, seed=0, leak=False):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (x1 + 0.6 * x2 + rng.normal(scale=0.7, size=n) > 0.4).astype(int)
    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)], "x1": x1.round(3), "x2": x2.round(3),
        "flag": rng.choice(["0", "1"], n), "city": rng.choice(["Kottayam", "Kochi", "Kollam"], n),
        "bill": [f"${v:,.2f}" for v in rng.normal(500, 100, n)], "churn": np.where(y == 1, "yes", "no"),
    })
    if leak:
        df["outcome_flag"] = df["churn"]
    df.to_csv(path, index=False)
    return path


def local_runner(script, output_dir, data_dir, timeout_s, memory, cpus, block=()):
    """Stands in for Docker: same script, container paths mapped to real folders."""
    script = script.replace("'/data/", "'" + str(data_dir).replace("\\", "/") + "/").replace("'/output'", "'" + str(output_dir).replace("\\", "/") + "'")
    start = time.monotonic()
    p = run_python_script(script, block=block)
    return SimpleNamespace(ok=p.returncode == 0, stdout=p.stdout, stderr=p.stderr, killed=False, timed_out=False,
                           duration_s=time.monotonic() - start, returncode=p.returncode)


def run(tmp_path, csv=None, **kw):
    csv = csv or churn_csv(tmp_path / "customers.csv")
    return bl.run_baseline(csv, "churn", goal="predict churn", runs_dir=tmp_path / "runs", mlflow_log=False,
                           sandbox_runner=local_runner, **kw)


def test_baseline_run_creates_everything_the_architecture_promises(tmp_path):
    s = run(tmp_path)
    assert s["ok"], s
    root = Path(s["run_dir"])
    paths = RunPaths(root)
    for f in (paths.input_csv, paths.state_json, paths.profile_json, paths.profile_txt, paths.splits_json):
        assert f.exists(), f
    attempt = paths.attempt_dir(1, "baseline")
    for name in ("script.py", "stdout.txt", "stderr.txt", "metrics.json"):
        assert (attempt / name).exists(), name
    state = load_state(paths)
    assert state.status == "baseline_done" and state.task == "classification" and state.goal == "predict churn"
    assert state.attempts[0]["id"] == "node_001_baseline" and state.attempts[0]["holdout_evaluated"] is False
    res = s["result"]
    assert res["baseline"]["metric"] == "roc_auc" and res["baseline"]["mean"] > 0.75 and res["holdout"] is None
    assert json.loads((attempt / "metrics.json").read_text())["baseline"] == res["baseline"]


def test_the_script_that_ran_is_saved_exactly_and_is_self_contained(tmp_path):
    s = run(tmp_path)
    script = (Path(s["attempt_dir"]) / "script.py").read_text()
    assert "def run_job(cfg)" in script and "RESULT_JSON:" in script
    assert "from tools" not in script and "import tools" not in script       # nothing from this project is imported inside the sandbox


def test_split_is_made_before_modelling_and_the_holdout_stays_locked_without_final(tmp_path):
    s = run(tmp_path)
    split = load_split(RunPaths(Path(s["run_dir"])).splits_json)
    assert not split["holdout_used"] and s["rows_holdout"] == len(split["holdout_idx"]) > 0
    assert split["input_rows"] == 700 and split["target"] == "churn"
    assert s["rows_dev"] + s["rows_holdout"] == 700


def test_final_run_scores_the_holdout_once_and_locks_it(tmp_path):
    s = run(tmp_path, final=True)
    assert s["ok"] and s["result"]["holdout"]["rows"] == s["rows_holdout"]
    paths = RunPaths(Path(s["run_dir"]))
    assert load_split(paths.splits_json)["holdout_used"]
    with pytest.raises(HoldoutAlreadyUsed):
        assert_holdout_unused(paths.splits_json)
    assert load_state(paths).attempts[0]["holdout_evaluated"] is True


def test_leaking_column_triggers_the_warning_and_drop_leaks_removes_it(tmp_path):
    csv = churn_csv(tmp_path / "leaky.csv", leak=True)
    s = run(tmp_path, csv=csv)
    assert "outcome_flag" in s["possible_leaks"] and s["suspicious"]
    assert any("outcome_flag" in w for w in s["profile_warnings"])
    fixed = run(tmp_path, csv=csv, drop_leaks=True)
    assert fixed["dropped_leaks"] == ["outcome_flag"] and not fixed["suspicious"]
    assert fixed["result"]["dropped_by_user"] == ["outcome_flag"] and fixed["result"]["baseline"]["mean"] < 0.95


def test_failures_are_reported_not_raised(tmp_path):
    def broken(script, output_dir, data_dir, timeout_s, memory, cpus):
        return SimpleNamespace(ok=False, stdout="", stderr="Traceback ... boom", killed=True, timed_out=False, duration_s=1.0, returncode=137)

    s = bl.run_baseline(churn_csv(tmp_path / "c.csv"), "churn", runs_dir=tmp_path / "runs", mlflow_log=False, sandbox_runner=broken)
    assert not s["ok"] and "out of memory" in s["error"] and "boom" in s["stderr_tail"]
    assert load_state(RunPaths(Path(s["run_dir"]))).status == "failed"


def test_too_few_rows_for_a_split_is_a_clear_error(tmp_path):
    tiny = tmp_path / "tiny.csv"
    pd.DataFrame({"x": range(6), "churn": ["a", "b"] * 3}).to_csv(tiny, index=False)
    s = bl.run_baseline(tiny, "churn", runs_dir=tmp_path / "runs", mlflow_log=False, sandbox_runner=local_runner)
    assert not s["ok"] and "Could not split" in s["error"]


def test_docker_off_is_explained_before_any_run_folder_is_created(tmp_path, monkeypatch):
    monkeypatch.setattr(bl, "docker_available", lambda: False)
    s = bl.run_baseline(churn_csv(tmp_path / "c.csv"), "churn", runs_dir=tmp_path / "runs", mlflow_log=False)
    assert not s["ok"] and "Docker is not running" in s["error"] and not (tmp_path / "runs").exists()


def test_regression_target_runs_end_to_end(tmp_path):
    rng = np.random.default_rng(5)
    n = 500
    x = rng.normal(size=n)
    csv = tmp_path / "price.csv"
    pd.DataFrame({"x": x.round(3), "g": rng.choice(list("abc"), n), "price": (50 + 10 * x + rng.normal(size=n)).round(2)}).to_csv(csv, index=False)
    s = bl.run_baseline(csv, "price", runs_dir=tmp_path / "runs", mlflow_log=False, sandbox_runner=local_runner)
    assert s["ok"] and s["task"] == "regression" and s["result"]["baseline"]["metric"] == "r2"


def test_format_results_lines(tmp_path):
    s = run(tmp_path)
    lines = bl.format_results(s["result"])
    assert lines[0].split()[:3] == ["model", "roc_auc", "f1"] and len(lines) == 4


# ---- MLflow (skipped when mlflow is not installed) ----
def test_mlflow_logger_records_params_metrics_and_artifacts(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    from tracking.mlflow_logger import log_baseline_run, tracking_uri

    s = run(tmp_path, final=True)
    paths = RunPaths(Path(s["run_dir"]))
    profile = json.loads(paths.profile_json.read_text())
    base = tmp_path / "mlruns"
    out = log_baseline_run(paths, load_state(paths), profile, s["result"], params={"seed": 0}, base=base)
    mlflow.set_tracking_uri(tracking_uri(base))
    run_ = mlflow.get_run(out["mlflow_run_id"])
    assert run_.data.params["target"] == "churn" and run_.data.params["seed"] == "0"
    assert run_.data.metrics["baseline_score"] == s["result"]["baseline"]["mean"]
    assert "cv_lightgbm_roc_auc" in run_.data.metrics and "holdout_roc_auc" in run_.data.metrics
    assert run_.data.tags["holdout_evaluated"] == "True" and run_.data.tags["run_id"] == paths.root.name
    names = {a.path for a in mlflow.MlflowClient().list_artifacts(out["mlflow_run_id"], "baseline")}
    assert {"baseline/metrics.json", "baseline/script.py", "baseline/splits.json"} <= names


def test_mlflow_problems_never_fail_the_run(tmp_path, monkeypatch):
    import tracking.mlflow_logger as ml

    def boom(*a, **k):
        raise RuntimeError("tracking store is locked")

    monkeypatch.setattr(ml, "log_baseline_run", boom)
    s = bl.run_baseline(churn_csv(tmp_path / "c.csv"), "churn", runs_dir=tmp_path / "runs", sandbox_runner=local_runner)
    assert s["ok"] and "tracking store is locked" in s["mlflow_error"]


# ---- a Windows-like host: the `resource` module does not exist ----
def test_baseline_works_without_the_resource_module(tmp_path):
    s = bl.run_baseline(churn_csv(tmp_path / "c.csv"), "churn", runs_dir=tmp_path / "runs", mlflow_log=False,
                        sandbox_runner=partial(local_runner, block=("resource",)))
    assert s["ok"], s
    assert s["result"]["peak_memory_mb"] is None and s["result"]["baseline"]["mean"] > 0.75


def test_mlflow_logging_copes_with_missing_peak_memory(tmp_path):
    pytest.importorskip("mlflow")
    from tracking.mlflow_logger import log_baseline_run

    s = bl.run_baseline(churn_csv(tmp_path / "c.csv"), "churn", runs_dir=tmp_path / "runs", mlflow_log=False,
                        sandbox_runner=partial(local_runner, block=("resource",)))
    paths = RunPaths(Path(s["run_dir"]))
    out = log_baseline_run(paths, load_state(paths), json.loads(paths.profile_json.read_text()), s["result"], base=tmp_path / "mlruns")
    assert out["mlflow_run_id"]

import numpy as np
import pandas as pd
import pytest

from sandbox.runner import docker_available, image_exists
from tests.helpers import run_python_script
from tools import sandbox_ml_check as sm


def classification_csv(path, n=500, leak=False, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (x1 + 0.5 * x2 + rng.normal(scale=0.8, size=n) > 0).astype(int)
    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "x1": x1.round(3), "x2": x2.round(3),
        "city": rng.choice(["Kottayam", "Kochi", "Kollam"], n),
        "bill": [f"${v:,.2f}" for v in rng.normal(500, 100, n)],        # numbers stored as text
        "churn": np.where(y == 1, "yes", "no"),
    })
    if leak:
        df["outcome_flag"] = df["churn"]
    df.to_csv(path, index=False)
    return path


def run_local(csv, target, drop=None, tmp=None, block=()):
    script = sm.build_script(str(csv), target, out_dir=str(tmp / "out"), drop=drop)
    r = run_python_script(script, block=block)
    return sm.parse_result(r.stdout), r


def test_template_has_no_unfilled_placeholders():
    s = sm.build_script("/data/x.csv", "y", seed=3, n_splits=4, drop=["a", "b"])
    import re
    assert re.findall(r"__[A-Z_]+__", s) == []             # every __PLACEHOLDER__ was filled
    assert '"/data/x.csv"' in s and "N_SPLITS = 4" in s and '["a", "b"]' in s


def test_parse_result_reads_the_last_marker_line():
    out = "noise\nRESULT_JSON:{\"a\": 1}\nmore noise\n"
    assert sm.parse_result(out) == {"a": 1}
    assert sm.parse_result("nothing here") is None


def test_suspicious_scores_ignores_dummy_models():
    res = {"models": {"dummy_majority": {"accuracy": {"mean": 1.0}}, "lightgbm": {"roc_auc": {"mean": 0.999}}}}
    assert sm.suspicious_scores(res) == ["lightgbm roc_auc=0.999"]
    assert sm.suspicious_scores({"models": {"lightgbm": {"roc_auc": {"mean": 0.85}}}}) == []


def test_run_ml_check_explains_when_docker_is_off(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "docker_available", lambda: False)
    r = sm.run_ml_check(classification_csv(tmp_path / "a.csv"), "churn", tmp_path / "o")
    assert not r["ok"] and "Docker" in r["error"]


# ---- the template itself, run with the local Python (needs scikit-learn and lightgbm installed) ----
def test_template_runs_and_scores_a_clean_table(tmp_path):
    pytest.importorskip("sklearn"); pytest.importorskip("lightgbm")
    res, r = run_local(classification_csv(tmp_path / "c.csv"), "churn", tmp=tmp_path)
    assert res is not None, r.stderr[-800:]
    assert res["task"] == "classification" and res["classes"] == ["no", "yes"]
    assert res["dropped_columns"] == {"customer_id": "ID-like"}        # ID-like column removed automatically
    assert res["features_numeric"] == 3                                 # x1, x2 and the "$..." bill converted to numbers
    assert res["models"]["lightgbm"]["roc_auc"]["mean"] > 0.75
    assert res["models"]["dummy_majority"]["roc_auc"]["mean"] == 0.5
    assert (tmp_path / "out" / "metrics.json").exists()
    assert sm.suspicious_scores(res) == []


def test_template_flags_a_leaking_column_by_a_perfect_score_and_drop_fixes_it(tmp_path):
    pytest.importorskip("sklearn"); pytest.importorskip("lightgbm")
    csv = classification_csv(tmp_path / "l.csv", leak=True)
    leaky, _ = run_local(csv, "churn", tmp=tmp_path)
    assert sm.suspicious_scores(leaky)
    honest, _ = run_local(csv, "churn", drop=["outcome_flag"], tmp=tmp_path)
    assert honest["dropped_by_user"] == ["outcome_flag"] and not sm.suspicious_scores(honest)


def test_template_handles_a_regression_target(tmp_path):
    pytest.importorskip("sklearn"); pytest.importorskip("lightgbm")
    rng = np.random.default_rng(2)
    n = 400
    x = rng.normal(size=n)
    pd.DataFrame({"x": x.round(3), "grp": rng.choice(list("abc"), n), "price": (50 + 10 * x + rng.normal(size=n)).round(2)}).to_csv(tmp_path / "r.csv", index=False)
    res, r = run_local(tmp_path / "r.csv", "price", tmp=tmp_path)
    assert res is not None, r.stderr[-800:]
    assert res["task"] == "regression" and res["models"]["ridge"]["r2"]["mean"] > 0.8


def test_missing_target_is_reported_not_crashed(tmp_path):
    pytest.importorskip("sklearn"); pytest.importorskip("lightgbm")
    res, _ = run_local(classification_csv(tmp_path / "m.csv"), "no_such_column", tmp=tmp_path)
    assert res["error"] == "target not found"


# ---- the same job inside the real sandbox ----
needs_docker = pytest.mark.skipif(
    not (docker_available() and image_exists()), reason="Docker not running or autods-sandbox image not built")


@pytest.mark.docker
@needs_docker
def test_real_ml_job_fits_in_the_sandbox(tmp_path):
    r = sm.run_ml_check(classification_csv(tmp_path / "d.csv", n=1500), "churn", tmp_path / "o", memory="1g", timeout_s=300)
    assert r["ok"], r
    assert r["result"]["peak_memory_mb"] < 900
    assert (tmp_path / "o" / "metrics.json").exists()


def test_template_runs_on_a_windows_like_host_without_the_resource_module(tmp_path):
    pytest.importorskip("sklearn"); pytest.importorskip("lightgbm")
    res, r = run_local(classification_csv(tmp_path / "w.csv"), "churn", tmp=tmp_path, block=("resource",))
    assert res is not None, r.stderr[-800:]
    assert res["peak_memory_mb"] is None and res["models"]["lightgbm"]["roc_auc"]["mean"] > 0.75

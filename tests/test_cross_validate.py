import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("lightgbm")

from tests.helpers import run_python_script  # noqa: E402
from tools import cross_validate as cv  # noqa: E402
from tools.make_split import make_split  # noqa: E402


def raw_table(n=600, seed=0, leak=False):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (x1 + 0.6 * x2 + rng.normal(scale=0.7, size=n) > 0.4).astype(int)
    df = pd.DataFrame({
        "customer_id": [str(100000 + i) for i in range(n)],                         # ID-like
        "x1": x1.round(3).astype(str), "x2": x2.round(3).astype(str),
        "flag": rng.choice(["0", "1"], n),                                          # whole-number codes -> categorical
        "visits": rng.integers(0, 6, n).astype(str),                                # small counts -> categorical
        "bill": [f"${v:,.2f}" for v in rng.normal(500, 100, n)],                    # numbers stored as text
        "city": rng.choice(["Kottayam", "Kochi", "Kollam"], n),
        "joined": [str(pd.Timestamp("2022-01-01") + pd.Timedelta(days=int(d)))[:10] for d in rng.integers(0, 700, n)],
        "note": [f"topic {i % 100}" for i in range(n)],                             # 100 distinct values, not unique per row
        "const": "1", "empty": "",
        "churn": np.where(y == 1, "yes", "no"),
    })
    df.loc[:9, "x1"] = ""                                                           # blanks and tokens
    df.loc[10:14, "city"] = "N/A"
    if leak:
        df["outcome_flag"] = df["churn"]
    return df


def write_job(tmp_path, df, target, task, **extra):
    csv, sp = tmp_path / "data.csv", tmp_path / "splits.json"
    df.to_csv(csv, index=False)
    sp.write_text(json.dumps(make_split(df[target], task, seed=1)), encoding="utf-8")
    cfg = {"data_csv": str(csv), "splits_json": str(sp), "target": target, "task": task, "seed": 0, "folds": 5,
           "final": False, **extra}
    return cfg


def test_cleaning_rules_classify_columns_as_documented():
    X, y_clean, info = cv.prepare_table(raw_table(), "churn")
    assert info["dropped_columns"]["customer_id"] == "ID-like"
    assert info["dropped_columns"]["joined"].startswith("date column")
    assert "too many distinct values" in info["dropped_columns"]["note"]
    assert info["dropped_columns"]["const"] == "empty or constant" and info["dropped_columns"]["empty"] == "empty or constant"
    assert set(info["coded_categorical"]) == {"flag", "visits"}
    assert info["numeric_as_text"] == ["bill"] and "bill" in info["numeric"]
    assert set(info["numeric"]) == {"x1", "x2", "bill"} and "city" in info["categorical"]
    assert X["x1"].isna().sum() == 10 and X["city"].isna().sum() == 5          # blanks and N/A became real missing values
    assert X["bill"].dtype.kind == "f" and X["flag"].dropna().isin(["0", "1"]).all()
    assert len(X) == len(y_clean) == 600                                       # all rows kept; the split picks rows later


def test_user_drop_list_is_applied_and_reported():
    X, _, info = cv.prepare_table(raw_table(), "churn", drop=["city", "not_a_column", "churn"])
    assert "city" not in X.columns and info["dropped_by_user"] == ["city"]


def test_binary_job_returns_the_documented_shape_and_never_touches_the_holdout_by_default(tmp_path):
    res = cv.run_job(write_job(tmp_path, raw_table(), "churn", "classification"))
    assert res["task"] == "classification" and res["classes"] == ["no", "yes"] and res["primary_metric"] == "roc_auc"
    assert set(res["models"]) == {"dummy_majority", "logistic", "lightgbm"}
    assert res["models"]["dummy_majority"]["roc_auc"]["mean"] == 0.5
    assert res["baseline"]["model"] in ("logistic", "lightgbm") and res["baseline"]["mean"] > 0.75
    assert res["holdout"] is None
    assert res["rows_dev"] + res["rows_holdout"] + res["rows_excluded_missing_target"] == 600
    assert res["rows_holdout"] > 0 and res["cv_folds"] == 5


def test_cross_validation_never_sees_holdout_rows(tmp_path):
    df = raw_table()
    cfg = write_job(tmp_path, df, "churn", "classification")
    first = cv.run_job(cfg)
    hold = json.load(open(cfg["splits_json"]))["holdout_idx"]
    scrambled = df.copy()
    rng = np.random.default_rng(9)
    scrambled.loc[hold, "x1"] = rng.normal(size=len(hold)).round(3).astype(str)           # change ONLY holdout rows
    scrambled.loc[hold, "churn"] = rng.choice(["yes", "no"], len(hold))
    scrambled.to_csv(cfg["data_csv"], index=False)
    second = cv.run_job(cfg)
    for m in ("logistic", "lightgbm"):
        assert first["models"][m]["roc_auc"] == second["models"][m]["roc_auc"]


def test_final_scores_the_holdout_once_with_a_gap_against_cv(tmp_path):
    res = cv.run_job(write_job(tmp_path, raw_table(), "churn", "classification", final=True))
    h = res["holdout"]
    assert h["model"] == res["baseline"]["model"] and h["rows"] == res["rows_holdout"]
    assert set(h["metrics"]) == {"roc_auc", "f1", "recall", "precision", "accuracy"}
    assert abs(h["gap_vs_cv"]) < 0.1                                                      # honest model, small gap


def test_leaking_column_gives_a_perfect_score(tmp_path):
    res = cv.run_job(write_job(tmp_path, raw_table(leak=True), "churn", "classification"))
    assert res["baseline"]["mean"] > 0.999
    honest = cv.run_job(write_job(tmp_path, raw_table(leak=True), "churn", "classification", drop=["outcome_flag"]))
    assert honest["baseline"]["mean"] < 0.95


def test_multiclass_and_regression_jobs(tmp_path):
    rng = np.random.default_rng(3)
    n = 500
    x = rng.normal(size=n)
    species = np.select([x < -0.4, x < 0.5], ["a", "b"], "c")
    multi = pd.DataFrame({"x": x.round(3).astype(str), "g": rng.choice(list("uvw"), n), "species": species})
    r = cv.run_job(write_job(tmp_path, multi, "species", "classification"))
    assert r["primary_metric"] == "f1_macro" and len(r["classes"]) == 3 and r["baseline"]["mean"] > 0.7
    reg = pd.DataFrame({"x": x.round(3).astype(str), "g": rng.choice(list("uvw"), n),
                        "price": (50 + 10 * x + rng.normal(size=n)).round(2).astype(str)})
    sub = tmp_path / "reg"
    sub.mkdir()
    rr = cv.run_job(write_job(sub, reg, "price", "regression"))
    assert rr["primary_metric"] == "r2" and rr["baseline"]["mean"] > 0.8 and "rmse" in rr["models"]["ridge"]


def test_rare_class_reduces_the_number_of_folds_instead_of_crashing(tmp_path):
    rng = np.random.default_rng(4)
    n = 400
    df = pd.DataFrame({"x": rng.normal(size=n).round(3).astype(str), "y": ["a"] * 392 + ["b"] * 8})
    res = cv.run_job(write_job(tmp_path, df, "y", "classification"))
    assert 2 <= res["cv_folds"] <= 5 and "error" not in res


def test_missing_target_column_and_no_features_are_reported(tmp_path):
    cfg = write_job(tmp_path, raw_table(), "churn", "classification")
    assert cv.run_job({**cfg, "target": "nope"})["error"] == "target not found"
    only = pd.DataFrame({"const": ["1"] * 100, "y": ["a", "b"] * 50})
    sub = tmp_path / "x"
    sub.mkdir()
    assert "no usable feature columns" in cv.run_job(write_job(sub, only, "y", "classification"))["error"]


def test_peak_memory_is_a_number_where_available_and_none_otherwise():
    here = cv.peak_memory_mb()
    assert here is None or here > 0
    root = str(__import__("pathlib").Path(__file__).resolve().parents[1])
    r = run_python_script(f"import sys; sys.path.insert(0, {root!r})\nfrom tools import cross_validate as cv\nprint(cv.peak_memory_mb())", block=("resource",))
    assert r.returncode == 0, r.stderr[-500:]                          # the library imports fine on a host without `resource`
    assert r.stdout.strip() == "None"

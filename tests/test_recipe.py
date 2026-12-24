import pandas as pd
import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")

from sandbox.runner import SandboxResult  # noqa: E402
from tests.helpers import run_python_script  # noqa: E402
from tools.make_split import make_split, save_split  # noqa: E402
from tools.recipe_run import run_recipe_attempt  # noqa: E402


def local_sandbox(script, output_dir, data_dir, timeout_s):
    table = (data_dir / "table.csv").as_posix()
    script = script.replace("/data/", data_dir.as_posix() + "/").replace("/tmp/table.csv", table)
    p = run_python_script(script)
    return SandboxResult(p.returncode, p.stdout, p.stderr, False, 1.0, output_dir)


def attempt(tmp_path, recipe):
    df = pd.DataFrame({"a": [str(i % 17) for i in range(200)], "b": [str(i % 5 * 1.5) if i % 9 else "" for i in range(200)],
                       "y": ["yes" if i % 17 > 11 else "no" for i in range(200)]})
    df.to_csv(tmp_path / "data.csv", index=False)
    save_split(tmp_path / "splits.json", make_split(df["y"], "classification"))
    return run_recipe_attempt(recipe, tmp_path / "data.csv", tmp_path / "splits.json", tmp_path / "attempt",
                              "y", "classification", ["logistic", "random_forest"], sandbox_runner=local_sandbox)


GOOD = """
def transform(X):
    X["a_times_b"] = pd.to_numeric(X["a"], errors="coerce") * pd.to_numeric(X["b"], errors="coerce")
    return X
"""


def test_good_recipe_runs_on_dev_rows_only(tmp_path):
    out = attempt(tmp_path, GOOD)
    assert out["ok"], out["error"]
    res = out["result"]
    assert "a_times_b" in res["recipe_columns"]
    assert res["rows_total"] == res["rows_dev"] == 160 and res["rows_holdout"] == 0
    assert set(res["models"]) == {"dummy_majority", "logistic", "random_forest"}
    assert "precision" in res["models"]["logistic"]


@pytest.mark.parametrize("body,word", [
    ('X["r"] = pd.to_numeric(X["a"]).rank()\n    return X', "row by row"),
    ("return X.head(5)", "every row"),
    ('X["y"] = "1"\n    return X', "target"),
    ('return X["missing_column"]', "missing_column"),
])
def test_bad_recipes_are_reported(tmp_path, body, word):
    out = attempt(tmp_path, f"def transform(X):\n    {body}\n")
    assert not out["ok"] and word in out["error"]

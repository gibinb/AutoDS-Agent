import numpy as np
import pandas as pd
import pytest

from tools.damage_dataset import ALL_OPS, DEFAULT_OPS, damage, score_detection, write_damaged
from tools.profile_dataset import load_table, profile_dataframe


def clean_table(n=400, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2022-01-01")
    return pd.DataFrame({
        "age": rng.normal(40, 10, n).round(1).astype(str),
        "income": rng.normal(50000, 9000, n).round(2).astype(str),
        "city": rng.choice(["Kottayam", "Kochi", "Thrissur", "Kollam"], n),
        "plan": rng.choice(["Basic", "Premium", "Standard"], n),
        "joined": [(start + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in rng.integers(0, 700, n)],
        "flag": rng.choice(["0", "1"], n),
        "churn": rng.choice(["yes", "no"], n, p=[0.3, 0.7]),
    })


def test_same_seed_same_damage_different_seed_different_damage():
    df = clean_table()
    a, la = damage(df, "churn", seed=7)
    b, lb = damage(df, "churn", seed=7)
    c, _ = damage(df, "churn", seed=8)
    assert a.equals(b) and la == lb
    assert not a.equals(c)


def test_target_values_are_never_changed():
    df = clean_table()
    d, _ = damage(df, "churn", ops=[o for o in DEFAULT_OPS if o != "duplicates"], seed=1)
    assert d["churn"].tolist() == df["churn"].tolist()
    d2, _ = damage(df, "churn", seed=1)                    # with duplicates the row order changes, the set of values does not
    assert set(d2["churn"]) == set(df["churn"])


def test_only_requested_ops_run_and_bad_input_is_rejected():
    df = clean_table()
    d, log = damage(df, "churn", ops=["missing"], seed=2)
    assert log["ops_applied"] == ["missing"] and list(d.columns) == list(df.columns)
    with pytest.raises(ValueError):
        damage(df, "churn", ops=["nope"])
    with pytest.raises(ValueError):
        damage(df, "churn", level="extreme")
    with pytest.raises(ValueError):
        damage(df, "no_such_target")


def test_the_log_matches_what_was_really_done():
    df = clean_table()
    d, log = damage(df, "churn", ops=["placeholders", "duplicates"], level="medium", seed=3)
    inj = log["injected"]
    assert len(d) == len(df) + inj["duplicates"]["rows"] == log["rows_after"]
    tokens = sum(d[c].str.strip().str.lower().isin({"n/a", "-", "?", "unknown", "null"}).sum() for c in d.columns)
    assert tokens >= inj["placeholders"]["cells"]
    assert int(d.duplicated().sum()) == inj["duplicates"]["duplicates_before"] + inj["duplicates"]["rows"]


def test_leak_columns_for_classification():
    df = clean_table()
    d, log = damage(df, "churn", ops=["leak"], seed=4)
    assert (d["churn_copy"] == d["churn"]).all()
    assert d.groupby("churn")["churn_code"].nunique().max() == 1 and d["churn_code"].nunique() == 2
    assert (d["churn_proxy"] == d["churn"]).mean() >= 0.99
    assert {x["column"] for x in log["injected"]["leaks"]} == {"churn_copy", "churn_code", "churn_proxy"}


def test_leak_column_for_regression_target():
    df = clean_table()
    d, log = damage(df, "income", ops=["leak"], seed=4)
    assert "income_scaled" in d.columns
    ratio = pd.to_numeric(d["income_scaled"]) / pd.to_numeric(d["income"])
    assert ratio.between(1.0000, 1.0002).all()


def test_mixed_dates_applied_when_a_date_column_exists_and_skipped_otherwise():
    d, log = damage(clean_table(), "churn", ops=["mixed_dates"], level="heavy", seed=5)
    assert log["injected"]["mixed_dates"]["columns"] == ["joined"]
    formats = {("-" if "-" in v[:5] is False else "") for v in d["joined"]}   # smoke: still strings
    assert d["joined"].str.len().nunique() > 1                                 # several formats are in use
    _, log2 = damage(clean_table().drop(columns=["joined"]), "churn", ops=["mixed_dates"], seed=5)
    assert "mixed_dates" in log2["ops_skipped"]


def test_profiler_catches_everything_that_is_detectable():
    df = clean_table()
    for level in ("light", "medium", "heavy"):
        for seed in range(4):
            d, log = damage(df, "churn", level=level, seed=seed)
            sc = score_detection(profile_dataframe(d, "churn"), log)
            missed = [(i["problem"], i["column"]) for i in sc["items"] if not i["detected"]]
            assert not missed, (level, seed, missed)
            assert sc["total"] >= 8


def test_scorer_is_not_trivially_generous():
    """The CLEAN table's profile must NOT get credit for problems that were never in it."""
    df = clean_table()
    d, log = damage(df, "churn", seed=1)
    sc = score_detection(profile_dataframe(df, "churn"), log)     # profile of the undamaged data
    assert sc["rate"] < 0.3
    assert not any(i["detected"] for i in sc["items"] if "leak" in i["problem"])


def test_id_column_is_optional_and_changes_duplicate_scoring():
    assert "id_column" not in DEFAULT_OPS and "id_column" in ALL_OPS
    d, log = damage(clean_table(), "churn", ops=["duplicates", "id_column"], seed=1)
    sc = score_detection(profile_dataframe(d, "churn"), log)
    assert any("ID column" in i["problem"] and i["detected"] for i in sc["items"])
    assert any("duplicates" in x for x in sc["not_scored"])


def test_write_damaged_roundtrip(tmp_path):
    df = clean_table()
    d, log = damage(df, "churn", seed=2)
    out = write_damaged(d, log, tmp_path / "out" / "t.csv")
    back, _ = load_table(out)
    assert len(back) == len(d)
    assert out.with_suffix(".damage_log.json").exists()


def test_regression_target_with_half_blanks_gets_a_numeric_leak_not_class_columns():
    rng = np.random.default_rng(3)
    n = 500
    y = pd.Series(rng.lognormal(1, 1, n).round(3).astype(str)).mask(rng.random(n) < 0.5, "")
    df = pd.DataFrame({"y": y, "x": rng.normal(size=n).round(3).astype(str), "g": rng.choice(["aa", "bb", "cc"], n)})
    d, log = damage(df, "y", ops=["leak"], seed=1)
    assert "y_scaled" in d.columns and "y_copy" not in d.columns
    sc = score_detection(profile_dataframe(d, "y"), log)
    assert sc["detected"] == sc["total"] == 1

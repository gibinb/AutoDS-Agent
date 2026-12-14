import numpy as np
import pandas as pd

from tools.column_relations import find_relations, relation_warnings
from tools.profile_dataset import profile_dataframe


def titanic_like(n=600, seed=0):
    rng = np.random.default_rng(seed)
    survived = rng.integers(0, 2, n)
    pclass = rng.integers(1, 4, n)
    embarked = rng.choice(["S", "C", "Q"], n, p=[0.7, 0.2, 0.1])
    return pd.DataFrame({
        "survived": survived.astype(str),
        "pclass": pclass.astype(str),
        "class": np.array(["First", "Second", "Third"])[pclass - 1],            # one-to-one with pclass
        "embarked": embarked,
        "embark_town": pd.Series(embarked).map({"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}).values,
        "alive": np.where(survived == 1, "yes", "no"),                           # recoding of the target
        "noise_a": rng.choice(list("abcdefgh"), n),
        "noise_b": rng.choice(list("pqrstuvw"), n),
        "age": rng.normal(35, 10, n).round(1).astype(str),
    })


def test_finds_target_recoding_and_redundant_pairs():
    r = find_relations(titanic_like(), target="survived")
    assert [x["column"] for x in r["target_leaks"]] == ["alive"]
    assert r["target_leaks"][0]["kind"] == "is a one-to-one recoding of"
    pairs = {frozenset(p) for p in r["one_to_one"]}
    assert frozenset(["pclass", "class"]) in pairs
    assert frozenset(["embarked", "embark_town"]) in pairs


def test_exact_copy_of_target_is_detected():
    df = titanic_like()
    df["survived_copy"] = df["survived"]
    r = find_relations(df, target="survived")
    kinds = {x["column"]: x["kind"] for x in r["target_leaks"]}
    assert kinds["survived_copy"] == "is an exact copy of"


def test_independent_columns_are_not_flagged():
    r = find_relations(titanic_like(), target="survived")
    flagged = {x["column"] for x in r["target_leaks"]}
    assert "noise_a" not in flagged and "noise_b" not in flagged and "pclass" not in flagged
    assert not any("noise_a" in p for p in r["one_to_one"])


def test_id_like_column_is_not_a_target_leak():
    df = titanic_like()
    df["row_id"] = [str(i) for i in range(len(df))]      # unique per row: "determines" everything by chance
    r = find_relations(df, target="survived")
    assert "row_id" not in {x["column"] for x in r["target_leaks"]}


def test_derived_column_is_reported_as_near_functional():
    df = titanic_like()
    df["is_first"] = np.where(df["pclass"] == "1", "yes", "no")     # derived from pclass, not the other way round
    r = find_relations(df, target="survived")
    assert any(x["determinant"] == "pclass" and x["determined"] == "is_first" for x in r["near_functional"])


def test_regression_target_numeric_copy_and_redundant_features():
    rng = np.random.default_rng(1)
    price = rng.normal(100, 20, 500)
    df = pd.DataFrame({
        "price": price.round(3).astype(str),
        "price_copy": (price * 1.0001).round(3).astype(str),      # almost identical to the target
        "area": rng.normal(50, 5, 500).round(2).astype(str),
    })
    df["area_sqft"] = (df["area"].astype(float) * 10.7639).round(2).astype(str)   # redundant feature
    r = find_relations(df, target="price")
    assert [x["column"] for x in r["target_leaks"]] == ["price_copy"]
    assert any({a, b} == {"area", "area_sqft"} for a, b, _ in r["high_correlation"])


def test_tiny_tables_are_skipped_not_crashing():
    r = find_relations(pd.DataFrame({"a": ["x", "y", "x"], "b": ["1", "2", "1"]}), target="a")
    assert "note" in r and r["target_leaks"] == []


def test_warnings_are_readable_and_profile_includes_them():
    p = profile_dataframe(titanic_like(), target="survived")
    text = " | ".join(p["warnings"])
    assert "possible LEAK: 'alive'" in text
    assert "carry the same information" in text
    assert "relations" in p


def test_regression_target_with_many_blanks_still_finds_a_numeric_copy():
    rng = np.random.default_rng(5)
    n = 600
    mass = rng.lognormal(1.0, 1.0, n).round(3)
    blank = rng.random(n) < 0.5                                    # half of the target is missing
    target = pd.Series(mass.astype(str)).mask(blank, "")
    copy = (pd.Series(mass * 1.00005).round(4).astype(str)).mask(blank, "")
    df = pd.DataFrame({"mass": target, "mass_copy": copy, "other": rng.normal(size=n).round(3).astype(str)})
    r = find_relations(df, target="mass")
    assert [x["column"] for x in r["target_leaks"]] == ["mass_copy"]


def test_mostly_blank_numeric_features_can_still_be_flagged_as_redundant():
    rng = np.random.default_rng(6)
    n = 600
    a = rng.normal(100, 15, n)
    blank = rng.random(n) < 0.4
    df = pd.DataFrame({
        "a": pd.Series(a.round(3).astype(str)).mask(blank, ""),
        "a_x2": pd.Series((a * 2).round(3).astype(str)).mask(blank, ""),
        "b": rng.normal(size=n).round(3).astype(str),
    })
    assert any({x, y} == {"a", "a_x2"} for x, y, _ in find_relations(df)["high_correlation"])

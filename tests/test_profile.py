import numpy as np
import pandas as pd

from tools.profile_dataset import load_table, profile_dataframe, profile_file, summarize_for_llm

MESSY = """id,age,city,monthly_bill,complaints,joined,left
1,34,Kottayam,450,2,12-03-2023,yes
2,250,kottayam ,N/A,0,2023/05/01,no
3,28,Kochi,380,-,15 Aug 2022,no
3,28,Kochi,380,-,15 Aug 2022,no
4,41,Kochi,"1,200",1,01-01-2023,no
5,39,Kottayam,510,0,03-02-2023,no
"""


def _messy_df(tmp_path):
    f = tmp_path / "customers.csv"
    f.write_text(MESSY, encoding="utf-8")
    df, meta = load_table(f)
    return f, df, meta


def test_load_detects_delimiter_and_encoding(tmp_path):
    f = tmp_path / "semi.csv"
    f.write_bytes("a;b\n1;caf\xe9\n2;x\n".encode("latin-1"))
    df, meta = load_table(f)
    assert meta["delimiter"] == ";"
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_rejects_unsupported_type(tmp_path):
    f = tmp_path / "x.pdf"
    f.write_text("hi")
    try:
        load_table(f)
        raise AssertionError("should have raised")
    except ValueError as e:
        assert "Unsupported" in str(e)


def test_finds_the_planted_problems(tmp_path):
    _, df, _ = _messy_df(tmp_path)
    p = profile_dataframe(df, target="left")
    cols = {c["name"]: c for c in p["columns"]}
    assert p["duplicate_rows"] == 1
    assert cols["age"]["max"] == 250                      # impossible age is visible
    assert cols["monthly_bill"]["kind"] == "numeric_as_text"  # "1,200" and N/A
    assert cols["monthly_bill"]["placeholder_tokens"] == 1
    assert cols["complaints"]["placeholder_tokens"] == 2     # the "-" cells
    assert cols["joined"]["kind"] == "datetime_like"      # mixed date formats
    assert cols["city"]["inconsistent_labels"]            # Kottayam vs kottayam
    assert p["target"]["task"] == "classification"


def test_id_like_and_constant_columns():
    df = pd.DataFrame({"uid": [str(i) for i in range(50)], "c": ["x"] * 50, "y": ["a", "b"] * 25})
    cols = {c["name"]: c for c in profile_dataframe(df)["columns"]}
    assert cols["uid"]["kind"] == "id_like"
    assert cols["c"]["kind"] == "constant"


def test_target_imbalance_warning_and_regression_guess():
    df = pd.DataFrame({"x": range(100), "y": ["no"] * 95 + ["yes"] * 5, "price": [i * 1.5 for i in range(100)]})
    p = profile_dataframe(df, target="y")
    assert any("imbalanced" in w for w in p["warnings"])
    assert profile_dataframe(df, target="price")["target"]["task"] == "regression"


def test_bad_target_name_raises():
    df = pd.DataFrame({"a": [1, 2, 3]})
    try:
        profile_dataframe(df, target="nope")
        raise AssertionError("should have raised")
    except ValueError as e:
        assert "not found" in str(e)


def test_summary_has_no_raw_rows_and_respects_limit(tmp_path):
    f, _, _ = _messy_df(tmp_path)
    p = profile_file(f, target="left")
    s = summarize_for_llm(p, max_chars=400)
    assert len(s) <= 400 + 20
    assert "Kottayam,450" not in s


# ---------- Week 1 extras: fixes found on the real Telco and Titanic files ----------
def test_few_whole_numbers_become_categorical_but_real_numbers_stay_numeric():
    n = 200
    df = pd.DataFrame({
        "senior": ["0", "1"] * (n // 2),                       # 0/1 flag
        "pclass": ["1", "2", "3", "3"] * (n // 4),             # classes stored as numbers
        "age": [str(20 + (i % 60) + 0.5) for i in range(n)],   # real numbers (not whole)
        "tenure": [str(i % 73) for i in range(n)],             # many whole numbers: stays numeric
    })
    cols = {c["name"]: c for c in profile_dataframe(df, relations=False)["columns"]}
    assert cols["senior"]["kind"] == "categorical" and cols["senior"]["numeric_coded"]
    assert cols["pclass"]["kind"] == "categorical"
    assert cols["age"]["kind"] == "numeric"
    assert cols["tenure"]["kind"] == "numeric"


def test_duplicates_without_key_ask_the_user_and_with_key_are_true_duplicates():
    base = pd.DataFrame({"a": ["x", "y", "z", "x"] * 10, "b": ["1", "2", "3", "1"] * 10})   # many repeated rows, no key
    p = profile_dataframe(base, relations=False)
    assert p["duplicates"]["key_columns"] == []
    assert "Ask the user" in p["duplicates"]["advice"]
    assert any("never drop them automatically" in w for w in p["warnings"])

    keyed = pd.DataFrame({"id": [str(i) for i in range(60)], "v": ["a", "b", "c"] * 20})
    keyed = pd.concat([keyed, keyed.iloc[:2]], ignore_index=True)    # two true duplicates, key included
    p2 = profile_dataframe(keyed, relations=False)
    assert p2["duplicates"]["key_columns"] == ["id"]
    assert "true duplicates" in p2["duplicates"]["advice"]


def test_blank_cells_in_a_numeric_column_get_a_specific_warning():
    n = 300
    df = pd.DataFrame({"total": [str(i * 1.5) for i in range(n)], "tenure": [str(i % 50 + 1) for i in range(n)]})
    df.loc[:2, "total"] = ""                                         # 3 blanks = 1%
    p = profile_dataframe(df, relations=False)
    assert any("'total' is numeric but has 3 blank cells" in w for w in p["warnings"])


def test_notable_missing_values_get_a_warning_from_five_percent():
    n = 200
    df = pd.DataFrame({"a": [str(i) + ".5" for i in range(n)], "b": ["u", "v"] * (n // 2)})
    df.loc[:19, "a"] = ""                                            # 10% missing
    p = profile_dataframe(df, relations=False)
    assert any("'a' has 10.0% missing values" in w for w in p["warnings"])


def test_outlier_warning_not_given_for_numeric_coded_categories():
    n = 300
    counts = ["0"] * 250 + ["1"] * 30 + ["2"] * 15 + ["8"] * 5          # a small count column with a long tail
    df = pd.DataFrame({"sibsp": counts, "x": [str(i) + ".1" for i in range(n)]})
    p = profile_dataframe(df, relations=False)
    assert not any("'sibsp' has many outliers" in w for w in p["warnings"])


def test_dirty_category_with_many_variants_is_still_checked_for_inconsistent_labels():
    # 4 real cities, but case variants and misspellings push the distinct count past 20.
    rng = np.random.default_rng(0)
    base = rng.choice(["Kottayam", "Kochi", "Thrissur", "Kollam"], 600)
    vals = []
    for i, v in enumerate(base):
        if i % 7 == 0:
            vals.append(v.upper())
        elif i % 11 == 0:
            vals.append(v.lower())
        elif i % 13 == 0:
            vals.append(v[:-1] + "x" + str(i % 9))       # misspelling variants
        else:
            vals.append(v)
    df = pd.DataFrame({"city": vals, "x": [str(i) + ".5" for i in range(600)]})
    col = {c["name"]: c for c in profile_dataframe(df, relations=False)["columns"]}["city"]
    assert col["n_unique"] > 20
    assert col.get("inconsistent_labels")


def test_blank_cell_warnings_are_grouped_when_many_columns_have_them():
    n = 300
    df = pd.DataFrame({f"m{i}": [str(j) + ".5" for j in range(n)] for i in range(4)})
    for c in df.columns:
        df.loc[:1, c] = ""                                            # same 2 rows blank in 4 columns
    p = profile_dataframe(df, relations=False)
    blank_warnings = [w for w in p["warnings"] if "blank cells" in w]
    assert len(blank_warnings) == 1 and "4 numeric columns" in blank_warnings[0]

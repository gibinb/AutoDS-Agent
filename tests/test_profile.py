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

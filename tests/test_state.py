import pytest

from agent.state import RunPaths, create_run, load_state, save_state
from tools.profile_dataset import load_table


def write_csv(path, text, enc="utf-8"):
    path.write_bytes(text.encode(enc))
    return path


def test_run_folder_has_the_documented_layout_and_a_normalized_copy(tmp_path):
    src = write_csv(tmp_path / "My Data.csv", "id;city;amount\n1;Kottayam;450\n2;Kochi;\n", "latin-1")   # semicolons, blank cell
    paths, state = create_run(src, "amount", goal="predict the amount", runs_dir=tmp_path / "runs")
    for sub in ("input", "splits", "attempts", "best", "outputs"):
        assert (paths.root / sub).is_dir()
    df, meta = load_table(paths.input_csv)
    assert meta["delimiter"] == ","                                  # normalized to a plain comma CSV
    assert list(df.columns) == ["id", "city", "amount"] and df.loc[1, "amount"] == ""
    assert state.n_rows == 2 and state.n_cols == 3 and state.goal == "predict the amount"
    assert len(state.source_sha256) == 64 and state.source_file == "My Data.csv"


def test_state_round_trip(tmp_path):
    src = write_csv(tmp_path / "d.csv", "a,b\n1,x\n2,y\n")
    paths, state = create_run(src, "b", runs_dir=tmp_path / "runs")
    state.status, state.task = "profiled", "classification"
    state.attempts.append({"id": "node_001_baseline", "score": 0.8})
    save_state(paths, state)
    again = load_state(RunPaths(paths.root))
    assert again == state


def test_unknown_target_and_unsupported_file_are_reported_clearly(tmp_path):
    src = write_csv(tmp_path / "d.csv", "a,b\n1,x\n")
    with pytest.raises(ValueError, match="not found"):
        create_run(src, "nope", runs_dir=tmp_path / "runs")
    pdf = write_csv(tmp_path / "d.pdf", "not a table")
    with pytest.raises(ValueError, match="Unsupported"):
        create_run(pdf, "a", runs_dir=tmp_path / "runs")


def test_two_runs_in_the_same_second_do_not_collide(tmp_path):
    src = write_csv(tmp_path / "d.csv", "a,b\n1,x\n")
    a, _ = create_run(src, "b", runs_dir=tmp_path / "runs")
    b, _ = create_run(src, "b", runs_dir=tmp_path / "runs")
    assert a.root != b.root and a.input_csv.exists() and b.input_csv.exists()

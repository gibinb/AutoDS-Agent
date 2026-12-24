import json

import pytest

pytest.importorskip("lightgbm")
pytest.importorskip("sklearn")
pytest.importorskip("langgraph")

from agent.graph import extract_code, run_agent  # noqa: E402
from agent.plan import save_plan  # noqa: E402
from agent.state import load_state, save_state  # noqa: E402
from tests.test_recipe import local_sandbox  # noqa: E402
from tools.baseline import run_baseline  # noqa: E402

GOOD = "```python\ndef transform(X):\n    X['a2'] = pd.to_numeric(X['a'], errors='coerce') ** 2\n    return X\n```"
BAD = "```python\ndef transform(X):\n    return X['nope']\n```"
PLAN = {"metric": {"name": "roc_auc", "reason": "x"}, "cleaning_steps": [], "feature_ideas": [], "drop_columns": [],
        "models": ["logistic"], "risks": []}


class Fake:
    def __init__(self, *texts):
        self.texts, self.prompts = list(texts), []

    def complete(self, prompt, **kw):
        self.prompts.append(prompt)
        return type("R", (), {"text": self.texts.pop(0), "model": "fake"})()


def approved_run(tmp_path):
    def baseline_sandbox(script, output_dir, data_dir, **kw):
        script = script.replace("'/output'", repr(output_dir.as_posix()))
        return local_sandbox(script, output_dir, data_dir, 600)

    (tmp_path / "d.csv").write_text("a,b,y\n" + "".join(f"{i % 17},{i % 5},{int(i % 17 > 9)}\n" for i in range(200)))
    s = run_baseline(tmp_path / "d.csv", "y", runs_dir=tmp_path / "runs", mlflow_log=False, sandbox_runner=baseline_sandbox)
    assert s["ok"], s
    from agent.state import RunPaths
    from pathlib import Path
    paths = RunPaths(Path(s["run_dir"]))
    save_plan(paths.root / "plan.json", PLAN)
    state = load_state(paths)
    state.status = "plan_approved"
    save_state(paths, state)
    return paths


def test_debugger_fixes_a_broken_recipe(tmp_path):
    paths = approved_run(tmp_path)
    client = Fake(BAD, GOOD)
    s = run_agent(paths.root, client, show=lambda *_: None, sandbox_runner=local_sandbox)
    assert s["ok"] and s["attempts"] == 2 and "delta" in s
    assert "nope" in client.prompts[1]
    assert load_state(paths).status == "agent_done"
    assert json.loads((paths.root / "outputs" / "agent_result.json").read_text())["ok"]


def test_stops_after_three_fixes(tmp_path):
    paths = approved_run(tmp_path)
    client = Fake(BAD, BAD, BAD, BAD)
    s = run_agent(paths.root, client, show=lambda *_: None, sandbox_runner=local_sandbox)
    assert not s["ok"] and s["attempts"] == 4 and not client.texts


def test_extract_code():
    assert extract_code("sure\n```python\nx = 1\n```\n") == "x = 1\n"
    assert extract_code("x = 1") == "x = 1\n"


def test_planted_fault_is_fixed_and_labelled(tmp_path):
    paths = approved_run(tmp_path)
    client = Fake(GOOD, GOOD)
    s = run_agent(paths.root, client, show=lambda *_: None, break_first=True, sandbox_runner=local_sandbox)
    assert s["ok"] and s["planted_fault"] and s["attempts"] == 2
    assert "planted_missing_column" in client.prompts[1]
    assert load_state(paths).status == "plan_approved"
    assert (paths.root / "outputs" / "agent_result_fault.json").exists()


def test_every_attempt_is_tracked(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    paths = approved_run(tmp_path)
    run_agent(paths.root, Fake(BAD, GOOD), show=lambda *_: None, mlflow_log=True, mlflow_base=tmp_path / "ml",
              sandbox_runner=local_sandbox)
    assert (paths.attempt_dir(3, "agent") / "metrics.json").exists()
    runs = mlflow.search_runs(experiment_names=["autods-agent"])
    assert sorted(runs["tags.ok"]) == ["False", "True"]

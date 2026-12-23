import json

import pytest

from agent.plan import save_plan
from agent.planner import PlanFailed, approve_plan, make_plan

COLS = ["id", "age", "y"]
GOOD = {"metric": {"name": "recall", "reason": "goal"}, "cleaning_steps": [], "feature_ideas": [],
        "drop_columns": [{"column": "id", "reason": "ID"}], "models": ["logistic"], "risks": []}
BASE = {"model": "logistic", "metric": "roc_auc", "mean": 0.8}


class Fake:
    def __init__(self, *texts):
        self.texts, self.prompts = list(texts), []

    def complete(self, prompt, **kw):
        self.prompts.append(prompt)
        return type("R", (), {"text": self.texts.pop(0), "model": "fake"})()


def plan_with(client, tmp_path):
    return make_plan(client, tmp_path, "catch leavers", COLS, "y", "classification", 2, "profile", BASE)


def test_good_first_answer(tmp_path):
    assert plan_with(Fake(json.dumps(GOOD)), tmp_path) == (GOOD, "fake", 1)
    assert (tmp_path / "planner_reply_1.txt").exists()


def test_one_repair_gets_the_error(tmp_path):
    client = Fake("not json", json.dumps(GOOD))
    assert plan_with(client, tmp_path)[2] == 2
    assert "No JSON object" in client.prompts[1]


def test_gives_up_after_one_repair(tmp_path):
    with pytest.raises(PlanFailed):
        plan_with(Fake("x", "y"), tmp_path)


def approve(tmp_path, answers, editor=lambda p: None, auto=False):
    path = save_plan(tmp_path / "plan.json", GOOD)
    it = iter(answers)
    return approve_plan(path, COLS, "y", "classification", 2, auto=auto, ask=lambda _: next(it),
                        show=lambda _: None, editor=editor)


def test_yes_no_auto(tmp_path):
    assert approve(tmp_path, ["y"]) == GOOD
    assert approve(tmp_path, ["n"]) is None
    assert approve(tmp_path, [], auto=True) == GOOD


def test_edit_is_checked(tmp_path):
    def break_it(path):
        save_plan(path, dict(GOOD, models=["nope"]))

    assert approve(tmp_path, ["e", "", "y", "n"], editor=break_it) is None

    def change_it(path):
        save_plan(path, dict(GOOD, models=["lightgbm"]))

    assert approve(tmp_path, ["e", "", "y"], editor=change_it)["models"] == ["lightgbm"]

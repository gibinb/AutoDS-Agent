import copy
import json

import pytest

from agent.plan import PlanError, load_plan, parse_plan, save_plan, validate_plan

COLS = ["customerID", "tenure", "TotalCharges", "Churn"]
GOOD = {
    "metric": {"name": "recall", "reason": "missing a leaver costs more"},
    "cleaning_steps": [{"column": "TotalCharges", "action": "blank means 0", "reason": "new customers"}],
    "feature_ideas": [{"name": "avg_charge", "columns": ["TotalCharges", "tenure"], "detail": "ratio"}],
    "drop_columns": [{"column": "customerID", "reason": "ID"}],
    "models": ["logistic", "lightgbm"],
    "risks": [],
}


def check(plan):
    return validate_plan(plan, COLS, "Churn", "classification", 2)


def changed(key, value):
    plan = copy.deepcopy(GOOD)
    plan[key] = value
    return plan


def test_good_plan_passes():
    assert check(GOOD) == []


@pytest.mark.parametrize("key,value,word", [
    ("metric", {"name": "r2", "reason": "x"}, "metric.name"),
    ("drop_columns", [{"column": "Churn", "reason": "x"}], "target"),
    ("cleaning_steps", [{"column": "totalcharges", "action": "x"}], "does not exist"),
    ("feature_ideas", [{"name": "f", "columns": ["Churn"]}], "target"),
    ("feature_ideas", [{"name": "f", "columns": ["customerID"]}], "drops"),
    ("models", ["neural_net"], "neural_net"),
    ("models", [], "1 to 3"),
    ("risks", "none", "must be a list"),
    ("drop_columns", [{"column": c, "reason": "x"} for c in COLS[:3]], "every feature"),
])
def test_bad_plans_are_rejected(key, value, word):
    assert any(word in e for e in check(changed(key, value)))


def test_wrong_types_do_not_crash():
    assert check(changed("drop_columns", [{"column": ["a"], "reason": "x"}]))
    assert check([])


def test_parse_handles_fences_and_bad_json():
    assert parse_plan("Here is the plan:\n```json\n" + json.dumps(GOOD) + "\n```") == GOOD
    with pytest.raises(PlanError):
        parse_plan('{"metric": }')
    with pytest.raises(PlanError):
        parse_plan("no plan here")


def test_save_and_load_with_bom(tmp_path):
    path = save_plan(tmp_path / "plan.json", GOOD)
    assert load_plan(path) == GOOD
    path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert load_plan(path) == GOOD

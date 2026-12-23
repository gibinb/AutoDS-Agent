"""The Planner's plan: its format and a strict checker. No LLM inside.

The Planner (an LLM) writes a plan, and the user may edit it by hand. Both can be wrong, so every plan passes
`validate_plan` before any code is written.

Format (JSON):
  {
    "metric": {"name": "recall", "reason": "..."},
    "cleaning_steps": [{"column": "TotalCharges", "action": "blank means 0", "reason": "..."}],
    "feature_ideas": [{"name": "avg_charge", "columns": ["TotalCharges", "tenure"], "detail": "..."}],
    "drop_columns": [{"column": "customerID", "reason": "ID"}],
    "models": ["logistic", "lightgbm"],
    "risks": ["..."]
  }
"""
from __future__ import annotations

import json
from pathlib import Path

LIST_KEYS = ("cleaning_steps", "feature_ideas", "drop_columns", "models", "risks")
CLASSIFIERS = ("logistic", "random_forest", "xgboost", "lightgbm")
REGRESSORS = ("ridge", "random_forest", "xgboost", "lightgbm")


class PlanError(ValueError):
    """The text is not a JSON object."""


def allowed_metrics(task: str, n_classes: int = 2) -> tuple:
    if task == "regression":
        return ("r2", "rmse", "mae")
    if n_classes == 2:
        return ("roc_auc", "f1", "recall", "accuracy")
    return ("f1_macro", "accuracy")


def parse_plan(text: str) -> dict:
    """Read the JSON object in `text`. LLMs often wrap it in ``` fences or add a sentence, so cut to the braces."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise PlanError("No JSON object found in the plan")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise PlanError(f"Plan is not valid JSON (line {e.lineno}, column {e.colno}): {e.msg}") from e


def _filled(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_plan(plan: dict, columns: list, target: str, task: str, n_classes: int = 2) -> list[str]:
    """Return a list of problems. An empty list means the plan can be used."""
    errors: list[str] = []
    if not isinstance(plan, dict):
        return ["The plan must be a JSON object"]

    metric = plan.get("metric")
    names = allowed_metrics(task, n_classes)
    if not isinstance(metric, dict) or metric.get("name") not in names:
        errors.append(f"metric.name must be one of {list(names)}")
    elif not _filled(metric.get("reason")):
        errors.append("metric.reason is missing")

    for key in LIST_KEYS:
        if not isinstance(plan.get(key), list):
            errors.append(f"'{key}' must be a list (use [] if there is nothing)")
    if errors:
        return errors

    def check_column(col, where):
        if not isinstance(col, str) or col not in columns:
            errors.append(f"{where}: column {col!r} does not exist (names are case-sensitive)")
        elif col == target:
            errors.append(f"{where}: the target '{target}' must not be used here")

    dropped = set()
    for i, item in enumerate(plan["drop_columns"], 1):
        where = f"drop_columns[{i}]"
        if not isinstance(item, dict) or not _filled(item.get("reason")):
            errors.append(f"{where} needs 'column' and 'reason'")
            continue
        check_column(item.get("column"), where)
        if isinstance(item.get("column"), str):
            dropped.add(item["column"])

    for i, item in enumerate(plan["cleaning_steps"], 1):
        where = f"cleaning_steps[{i}]"
        if not isinstance(item, dict) or not _filled(item.get("action")):
            errors.append(f"{where} needs 'column' and 'action'")
            continue
        check_column(item.get("column"), where)

    for i, item in enumerate(plan["feature_ideas"], 1):
        where = f"feature_ideas[{i}]"
        if (not isinstance(item, dict) or not _filled(item.get("name"))
                or not isinstance(item.get("columns"), list) or not item["columns"]):
            errors.append(f"{where} needs 'name' and a non-empty 'columns' list")
            continue
        for col in item["columns"]:
            check_column(col, where)
            if isinstance(col, str) and col in dropped:
                errors.append(f"{where}: uses '{col}', which the plan drops")

    models = REGRESSORS if task == "regression" else CLASSIFIERS
    if not 1 <= len(plan["models"]) <= 3:
        errors.append("'models' needs 1 to 3 entries")
    for m in plan["models"]:
        if m not in models:
            errors.append(f"models: {m!r} is not one of {list(models)}")

    if not all(isinstance(r, str) for r in plan["risks"]):
        errors.append("'risks' must be a list of sentences")

    if not [c for c in columns if c != target and c not in dropped]:
        errors.append("The plan drops every feature column")
    return errors


def save_plan(path, plan: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_plan(path) -> dict:
    return parse_plan(Path(path).read_text(encoding="utf-8-sig"))   # utf-8-sig: Windows editors may add a BOM

"""Planner (one strong-tier LLM call, one repair call if the plan is broken) and the plan approval step.

The LLM sees the profile summary (never raw rows), the goal and the baseline score.
Its answer is untrusted: it must pass `agent.plan.validate_plan`.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from agent.plan import (CLASSIFIERS, REGRESSORS, PlanError, allowed_metrics, load_plan, parse_plan, save_plan,
                        validate_plan)

PROMPT = Path(__file__).with_name("prompts") / "planner.md"


class PlanFailed(RuntimeError):
    """The Planner could not produce a valid plan, even after one repair."""


def build_prompt(goal: str, target: str, task: str, n_classes: int, profile_summary: str, baseline: dict) -> str:
    models = REGRESSORS if task == "regression" else CLASSIFIERS
    return (f"User goal: {goal or 'not given'}\nTarget column: {target}\nTask: {task}"
            f"{f' ({n_classes} classes)' if n_classes else ''}\n"
            f"Allowed metrics: {', '.join(allowed_metrics(task, n_classes))}\nAllowed models: {', '.join(models)}\n"
            f"Baseline to beat: {baseline['model']} {baseline['metric']} = {baseline['mean']}\n\n"
            f"Profile:\n{profile_summary}")


def check_text(text: str, columns: list, target: str, task: str, n_classes: int):
    """(plan or None, list of problems)."""
    try:
        plan = parse_plan(text)
    except PlanError as e:
        return None, [str(e)]
    return plan, validate_plan(plan, columns, target, task, n_classes)


def make_plan(client, run_dir, goal, columns, target, task, n_classes, profile_summary, baseline, fresh=False):
    """Return (plan, model used, number of calls). Every raw reply is saved in the run folder."""
    system = PROMPT.read_text(encoding="utf-8")
    prompt = build_prompt(goal, target, task, n_classes, profile_summary, baseline)
    ask, errors = prompt, []
    for attempt in (1, 2):
        reply = client.complete(ask, system=system, tier="strong", max_output_tokens=8192, use_cache=not fresh)
        (Path(run_dir) / f"planner_reply_{attempt}.txt").write_text(reply.text, encoding="utf-8")
        plan, errors = check_text(reply.text, columns, target, task, n_classes)
        if not errors:
            return plan, reply.model, attempt
        ask = (f"{prompt}\n\nYour previous answer:\n{reply.text[:4000]}\n\nIt was rejected:\n- "
               + "\n- ".join(errors) + "\nReply with the corrected JSON object only.")
    raise PlanFailed("Invalid plan after one repair: " + "; ".join(errors))


def format_plan(plan: dict) -> str:
    out = [f"Metric: {plan['metric']['name']}  ({plan['metric']['reason']})",
           f"Models: {', '.join(plan['models'])}", "Cleaning:"]
    out += [f"  - {s['column']}: {s['action']}" for s in plan["cleaning_steps"]] or ["  none"]
    out.append("New features:")
    out += [f"  - {f['name']} from {', '.join(f['columns'])}: {f.get('detail', '')}" for f in plan["feature_ideas"]] or ["  none"]
    out.append("Drop:")
    out += [f"  - {d['column']}: {d['reason']}" for d in plan["drop_columns"]] or ["  none"]
    out.append("Risks:")
    out += [f"  - {r}" for r in plan["risks"]] or ["  none"]
    return "\n".join(out)


def open_in_editor(path) -> None:
    code = shutil.which("code")          # VS Code; on Windows this finds code.cmd
    if code:
        subprocess.run([code, str(path)], check=False)


def approve_plan(plan_path, columns, target, task, n_classes, auto=False, ask=input, show=print, editor=open_in_editor):
    """yes / no / edit. Returns the approved plan, or None if rejected."""
    plan = load_plan(plan_path)
    show(format_plan(plan))
    if auto:
        return plan
    while True:
        choice = ask("\nApprove this plan? [y]es / [n]o / [e]dit: ").strip().lower()
        if choice in ("n", "no"):
            return None
        if choice in ("y", "yes"):
            if plan is not None:
                return plan
            show("The plan file still has problems. Choose edit or no.")
        elif choice in ("e", "edit"):
            editor(plan_path)
            ask(f"Edit and SAVE {plan_path}, then press Enter here: ")
            try:
                new = load_plan(plan_path)
                errors = validate_plan(new, columns, target, task, n_classes)
            except PlanError as e:
                errors = [str(e)]
            if errors:
                plan = None
                show("Problems:\n- " + "\n- ".join(errors))
            else:
                plan = new
                show(format_plan(plan))

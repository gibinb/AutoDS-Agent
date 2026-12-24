"""The agent loop: Coder -> Executor -> (Debugger -> Executor)*, built with LangGraph.

At most MAX_FIXES debugger calls, so one run costs at most 1 + MAX_FIXES workhorse requests.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agent.plan import load_plan
from agent.state import RunPaths, load_state, save_state
from tools.recipe_run import run_recipe_attempt

PROMPTS = Path(__file__).with_name("prompts")
MAX_FIXES = 3
FAULT = '    X["_check"] = X["planted_missing_column"]  # planted fault\n'


def plant_fault(recipe: str) -> str:
    """Break the first recipe on purpose, to show the Debugger working. Always reported as planted."""
    return re.sub(r"(def transform\(X\):[^\n]*\n)", lambda m: m.group(1) + FAULT, recipe, count=1)


class LoopState(TypedDict):
    recipe: str
    error: str
    result: dict | None
    attempts: int


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text, re.S)
    return (blocks[0] if blocks else text).strip() + "\n"


def build_graph(client, execute, context: str, fresh: bool = False, show=print, break_first: bool = False):
    coder = (PROMPTS / "coder.md").read_text(encoding="utf-8")
    debugger = (PROMPTS / "debugger.md").read_text(encoding="utf-8") + "\n" + coder

    def ask(system, prompt):
        reply = client.complete(prompt, system=system, tier="workhorse", max_output_tokens=8192, use_cache=not fresh)
        show(f"  (answered by {reply.model})")
        return extract_code(reply.text)

    def code(state):
        show("Coder is writing the recipe ...")
        recipe = ask(coder, context)
        if break_first:
            show("PLANTED FAULT: a missing column is added to the first recipe on purpose")
            recipe = plant_fault(recipe)
        return {"recipe": recipe}

    def run(state):
        number = state["attempts"] + 1
        show(f"Executor: attempt {number} ...")
        out = execute(state["recipe"], number)
        if not out["ok"]:
            show("  failed: " + out["error"].strip().splitlines()[-1][:300])
        return {"attempts": number, "error": out["error"], "result": out["result"]}

    def debug(state):
        show("Debugger is fixing it ...")
        return {"recipe": ask(debugger, f"{context}\n\nFailed recipe:\n```python\n{state['recipe']}```\n\n"
                                        f"Error:\n{state['error'][-2000:]}")}

    def route(state):
        return END if state["result"] or state["attempts"] > MAX_FIXES else "debugger"

    g = StateGraph(LoopState)
    g.add_node("coder", code)
    g.add_node("executor", run)
    g.add_node("debugger", debug)
    g.add_edge(START, "coder")
    g.add_edge("coder", "executor")
    g.add_conditional_edges("executor", route, ["debugger", END])
    g.add_edge("debugger", "executor")
    return g.compile()


def run_agent(run_dir, client, fresh=False, show=print, break_first=False, mlflow_log=False, mlflow_base=None,
              **runner) -> dict:
    """Run the loop on a run folder whose plan was approved. Returns a summary dict."""
    paths = RunPaths(Path(run_dir))
    state = load_state(paths)
    if state.status not in ("plan_approved", "agent_done", "agent_failed"):
        raise ValueError(f"This run has no approved plan (status: {state.status}). Run `plan` first.")
    plan = load_plan(paths.root / "plan.json")
    baseline = json.loads((paths.attempt_dir(1, "baseline") / "metrics.json").read_text(encoding="utf-8"))
    context = (f"Target (not in X): {state.target}\nTask: {state.task}\nUser goal: {state.goal}\n\n"
               f"Approved plan:\n{json.dumps(plan, indent=1)}\n\n"
               f"Profile:\n{paths.profile_txt.read_text(encoding='utf-8')}")
    drop = [d["column"] for d in plan["drop_columns"]]

    def execute(recipe, number):
        folder = paths.attempt_dir(number + 1, "fault" if break_first else "agent")
        out = run_recipe_attempt(recipe, paths.input_csv, paths.splits_json, folder,
                                 state.target, state.task, plan["models"], drop=drop, **runner)
        if mlflow_log:                              # tracking must never stop the run
            try:
                from tracking.mlflow_logger import log_agent_attempt

                log_agent_attempt(paths, state, number, folder, out, planted_fault=break_first, base=mlflow_base)
            except Exception as e:  # noqa: BLE001
                show(f"  MLflow logging skipped: {type(e).__name__}: {e}")
        return out

    final = build_graph(client, execute, context, fresh, show, break_first).invoke(
        {"recipe": "", "error": "", "result": None, "attempts": 0})
    result = final["result"]
    summary = {"ok": bool(result), "attempts": final["attempts"], "baseline": baseline["baseline"],
               "error": final["error"]}
    if result:
        best = result["baseline"]                      # harness key: the best non-dummy model of this attempt
        summary.update(best=best, metrics=result["models"][best["model"]], models=result["models"],
                       baseline_metrics=baseline["models"][baseline["baseline"]["model"]],
                       delta=round(best["mean"] - baseline["baseline"]["mean"], 4))
    summary["planted_fault"] = break_first
    if not break_first:                            # a fault test never overwrites the real result
        state.status = "agent_done" if result else "agent_failed"
    state.attempts.append({k: summary.get(k) for k in ("ok", "attempts", "best", "delta", "planted_fault")})
    save_state(paths, state)
    out = paths.root / "outputs" / ("agent_result_fault.json" if break_first else "agent_result.json")
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

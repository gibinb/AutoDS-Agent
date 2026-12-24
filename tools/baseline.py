"""Run the BASELINE for one dataset: the yardstick the agent must beat from Week 3 on. No LLM involved.

Flow (all numbers come from code that runs in the Docker sandbox):
  create run folder + normalized CSV copy -> profile -> split (dev rows + LOCKED holdout) ->
  run tools/cross_validate.py in the sandbox (dummy floor, linear model, LightGBM, K-fold CV on the dev rows) ->
  optionally score the holdout ONCE (final=True) -> save script, logs, metrics.json -> log to MLflow.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from agent.state import RunPaths, create_run, load_state, save_state
from sandbox.runner import DEFAULT_IMAGE, docker_available, image_exists, run_code
from tools.make_split import (HoldoutAlreadyUsed, assert_holdout_unused, mark_holdout_used, make_split, save_split)
from tools.profile_dataset import profile_file, summarize_for_llm
from tools.sandbox_ml_check import parse_result, suspicious_scores

LIB = Path(__file__).with_name("cross_validate.py")
NODE = (1, "baseline")


def build_script(cfg: dict) -> str:
    """The exact text the sandbox runs: the whole library plus a tiny main."""
    lib = LIB.read_text(encoding="utf-8")
    main = (
        "\n\n# ---- run ----\n"
        "import json as _json\n"
        f"_cfg = {cfg!r}\n"
        "_res = run_job(_cfg)\n"
        "os.makedirs(_cfg['out_dir'], exist_ok=True)\n"
        "with open(os.path.join(_cfg['out_dir'], 'metrics.json'), 'w') as _f:\n"
        "    _json.dump(_res, _f, indent=2)\n"
        "print('RESULT_JSON:' + _json.dumps(_res))\n"
    )
    return lib + main


def format_results(res: dict) -> list[str]:
    """Readable table lines for the CLI."""
    if res["task"] == "regression":
        metrics = ["r2", "rmse", "mae"]
    elif res.get("classes") and len(res["classes"]) == 2:
        metrics = ["roc_auc", "f1", "recall", "precision", "accuracy"]
    else:
        metrics = ["accuracy", "f1_macro"]
    lines = [f"{'model':<16}" + "".join(f"{m:>11}" for m in metrics) + f"{'seconds':>10}"]
    for name, row in res["models"].items():
        lines.append(f"{name:<16}" + "".join(f"{row[m]['mean']:>11}" for m in metrics) + f"{row['seconds']:>10}")
    return lines


def run_baseline(
    csv_path,
    target: str,
    goal: str = "",
    drop: list[str] | None = None,
    drop_leaks: bool = False,
    final: bool = False,
    seed: int = 0,
    folds: int = 5,
    holdout_frac: float = 0.2,
    memory: str = "2g",
    cpus: float = 2.0,
    timeout_s: int = 900,
    mlflow_log: bool = True,
    runs_dir: Path | None = None,
    label: str | None = None,
    sandbox_runner=run_code,
    image: str = DEFAULT_IMAGE,
) -> dict:
    """Returns a summary dict. `ok` is False (with `error`) when something stops the run; nothing is raised for
    expected problems such as Docker being off."""
    if sandbox_runner is run_code:
        if not docker_available():
            return {"ok": False, "error": "Docker is not running. Start Docker Desktop and wait for 'Engine running'."}
        if not image_exists(image):
            return {"ok": False, "error": f"Image '{image}' not found. Build it: docker build -t {image} sandbox"}

    paths, state = create_run(csv_path, target, goal=goal, label=label, runs_dir=runs_dir)
    summary: dict = {"ok": False, "run_dir": str(paths.root), "run_id": state.run_id}

    # ---- profile ----
    profile = profile_file(paths.input_csv, target)
    paths.profile_json.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    paths.profile_txt.write_text(summarize_for_llm(profile), encoding="utf-8")
    task = profile["target"]["task"]
    state.task, state.status = task, "profiled"
    save_state(paths, state)
    leaks = [r["column"] for r in profile.get("relations", {}).get("target_leaks", [])]
    drop = list(drop or [])
    if drop_leaks:
        drop += [c for c in leaks if c not in drop]
    summary.update(task=task, profile_warnings=profile["warnings"], possible_leaks=leaks,
                   dropped_leaks=[c for c in leaks if c in drop])

    # ---- split (once, before any fitting) ----
    df = pd.read_csv(paths.input_csv, dtype=str, keep_default_na=False)
    try:
        split = make_split(df[target], task, holdout_frac=holdout_frac, seed=seed)
    except ValueError as e:
        state.status = "failed"
        save_state(paths, state)
        summary["error"] = f"Could not split the data: {e}"
        return summary
    save_split(paths.splits_json, split, extra={"target": target, "input_rows": int(len(df))})
    state.status = "split"
    save_state(paths, state)
    summary.update(rows_dev=len(split["dev_idx"]), rows_holdout=len(split["holdout_idx"]))

    # ---- run the modelling library in the sandbox ----
    try:
        if final:
            assert_holdout_unused(paths.splits_json)
    except HoldoutAlreadyUsed as e:
        summary["error"] = str(e)
        return summary
    attempt = paths.attempt_dir(*NODE)
    attempt.mkdir(parents=True, exist_ok=True)
    cfg = {"data_csv": "/data/data.csv", "splits_json": "/data/splits.json", "target": target, "task": task,
           "drop": drop, "seed": seed, "folds": folds, "final": bool(final), "out_dir": "/output"}
    script = build_script(cfg)
    (attempt / "script.py").write_text(script, encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="autods_data_") as tmp:        # mount only these two files (least privilege)
        shutil.copy(paths.input_csv, Path(tmp) / "data.csv")
        shutil.copy(paths.splits_json, Path(tmp) / "splits.json")
        res = sandbox_runner(script, output_dir=attempt, data_dir=Path(tmp), timeout_s=timeout_s, memory=memory, cpus=cpus)
    (attempt / "stdout.txt").write_text(res.stdout, encoding="utf-8")
    (attempt / "stderr.txt").write_text(res.stderr, encoding="utf-8")
    parsed = parse_result(res.stdout)
    if not res.ok or parsed is None or "error" in parsed:
        state.status = "failed"
        save_state(paths, state)
        reason = ("killed (out of memory): raise the memory limit" if res.killed else
                  "timed out: raise the timeout" if res.timed_out else (parsed or {}).get("error", "script failed"))
        summary["error"] = f"Baseline failed: {reason}"
        summary["stderr_tail"] = res.stderr[-1500:]
        return summary

    if final:
        mark_holdout_used(paths.splits_json)                                # the holdout is now spent
    sus = suspicious_scores(parsed)
    state.status = "baseline_done"
    state.attempts.append({"id": f"node_{NODE[0]:03d}_{NODE[1]}", "model": parsed["baseline"]["model"],
                           "metric": parsed["baseline"]["metric"], "cv_mean": parsed["baseline"]["mean"],
                           "holdout_evaluated": bool(final)})
    if sus:
        state.notes.append("Near-perfect score (" + ", ".join(sus) + "): check for a leaking column.")
    save_state(paths, state)
    summary.update(ok=True, result=parsed, suspicious=sus, wall_seconds=round(res.duration_s, 1),
                   attempt_dir=str(attempt), memory_limit=memory)

    # ---- MLflow (never fails the run) ----
    if mlflow_log:
        try:
            from tracking.mlflow_logger import log_baseline_run

            summary["mlflow"] = log_baseline_run(paths, state, profile, parsed, params={"seed": seed, "folds": folds, "drop": ",".join(drop)})
        except Exception as e:  # noqa: BLE001
            summary["mlflow_error"] = f"{type(e).__name__}: {e}"
    return summary

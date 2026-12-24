"""HOST side: run one recipe in the sandbox. Only the DEV rows are mounted, so the holdout is not even there."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd

from sandbox.runner import run_code
from tools.make_split import load_split, save_split
from tools.sandbox_ml_check import parse_result

LIB = Path(__file__).with_name("cross_validate.py")
HARNESS = Path(__file__).with_name("recipe_harness.py")


def build_script(cfg: dict) -> str:
    main = ("\n\n# ---- run ----\n"
            f"_res = run_recipe({cfg!r})\n"
            "print('RESULT_JSON:' + json.dumps(_res))\n")
    return LIB.read_text(encoding="utf-8") + "\n\n" + HARNESS.read_text(encoding="utf-8") + main


def run_recipe_attempt(recipe: str, input_csv, splits_json, attempt_dir, target: str, task: str, models: list,
                       drop=(), seed: int = 0, folds: int = 5, timeout_s: int = 600, sandbox_runner=run_code) -> dict:
    """Returns {"ok", "result", "error"}. `error` is the text the Debugger will read."""
    attempt = Path(attempt_dir)
    attempt.mkdir(parents=True, exist_ok=True)
    (attempt / "recipe.py").write_text(recipe, encoding="utf-8")
    split = load_split(splits_json)
    dev = split["dev_idx"]
    cfg = {"data_csv": "/data/data.csv", "splits_json": "/data/splits.json", "tmp_csv": "/tmp/table.csv",
           "target": target, "task": task, "models": list(models), "drop": list(drop), "seed": seed,
           "folds": folds, "final": False, "recipe": recipe}
    script = build_script(cfg)
    (attempt / "script.py").write_text(script, encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="autods_dev_") as tmp:
        df = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
        df.iloc[dev].to_csv(Path(tmp) / "data.csv", index=False, encoding="utf-8")
        save_split(Path(tmp) / "splits.json", dict(split, dev_idx=list(range(len(dev))), holdout_idx=[]))
        res = sandbox_runner(script, output_dir=attempt, data_dir=Path(tmp), timeout_s=timeout_s)
    (attempt / "stdout.txt").write_text(res.stdout, encoding="utf-8")
    (attempt / "stderr.txt").write_text(res.stderr, encoding="utf-8")
    parsed = parse_result(res.stdout)
    if res.ok and parsed and "error" not in parsed:
        (attempt / "metrics.json").write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        return {"ok": True, "result": parsed, "error": ""}
    if res.timed_out:
        error = "timed out"
    elif res.killed:
        error = "killed: out of memory"
    else:
        error = (parsed or {}).get("error") or res.stderr[-2000:] or "no result printed"
    return {"ok": False, "result": None, "error": error}

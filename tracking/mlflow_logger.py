"""Log a baseline run to MLflow (a local SQLite database, no server needed).

View the runs:   mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db      then open http://localhost:5000
(run it from the project folder; the `mlruns/` folder is ignored by Git).

MLflow is imported lazily, so the rest of the project works without it (use --no-mlflow on the CLI).
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "autods-agent"


def tracking_uri(base: Path | None = None) -> str:
    base = Path(base) if base else ROOT / "mlruns"
    base.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + (base / "mlflow.db").resolve().as_posix()


def log_baseline_run(paths, state, profile: dict, result: dict, params: dict | None = None, base: Path | None = None) -> dict:
    """paths: RunPaths, state: RunState, profile: profile dict, result: metrics dict from the sandbox."""
    import mlflow

    base_dir = Path(base) if base else ROOT / "mlruns"
    uri = tracking_uri(base_dir)
    mlflow.set_tracking_uri(uri)
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        art = (base_dir / "artifacts").resolve()
        art.mkdir(parents=True, exist_ok=True)
        exp_id = mlflow.create_experiment(EXPERIMENT, artifact_location=art.as_uri())
    else:
        exp_id = exp.experiment_id

    attempt = Path(paths.attempt_dir(1, "baseline"))
    with mlflow.start_run(experiment_id=exp_id, run_name=state.run_id) as run:
        mlflow.set_tags({"run_id": state.run_id, "dataset": state.source_file, "stage": "baseline",
                         "task": result["task"], "holdout_evaluated": str(bool(result.get("holdout")))})
        mlflow.log_params({
            "target": state.target, "task": result["task"], "goal": (state.goal or "")[:250],
            "rows_total": result["rows_total"], "rows_dev": result["rows_dev"], "rows_holdout": result["rows_holdout"],
            "features_numeric": result["features_numeric"], "features_categorical": result["features_categorical"],
            "cv_folds": result["cv_folds"], "primary_metric": result["primary_metric"],
            **{k: v for k, v in (params or {}).items()},
        })
        for model, row in result["models"].items():
            for metric, val in row.items():
                if isinstance(val, dict):
                    mlflow.log_metric(f"cv_{model}_{metric}", val["mean"])
                    mlflow.log_metric(f"cv_{model}_{metric}_std", val["std"])
            mlflow.log_metric(f"fit_seconds_{model}", row["seconds"])
        mlflow.log_metric("baseline_score", result["baseline"]["mean"])
        if result.get("peak_memory_mb") is not None:              # None on hosts without the `resource` module
            mlflow.log_metric("peak_memory_mb", result["peak_memory_mb"])
        mlflow.log_metric("job_seconds", result["total_seconds"])
        if result.get("holdout"):
            for metric, val in result["holdout"]["metrics"].items():
                mlflow.log_metric(f"holdout_{metric}", val)
            mlflow.log_metric("holdout_gap_vs_cv", result["holdout"]["gap_vs_cv"])
        mlflow.log_dict(profile.get("warnings", []), "profile_warnings.json")
        for f in (attempt / "metrics.json", attempt / "script.py", paths.profile_txt, paths.splits_json):
            if Path(f).exists():
                mlflow.log_artifact(str(f), artifact_path="baseline")
        return {"mlflow_run_id": run.info.run_id, "experiment": EXPERIMENT, "tracking_uri": uri,
                "ui_command": "mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db"}


def log_agent_attempt(paths, state, number: int, folder, out: dict, planted_fault: bool = False, base: Path | None = None) -> str:
    """One MLflow run per agent attempt, failed ones included. Returns the MLflow run id."""
    import mlflow

    base_dir = Path(base) if base else ROOT / "mlruns"
    mlflow.set_tracking_uri(tracking_uri(base_dir))
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        art = (base_dir / "artifacts").resolve()
        art.mkdir(parents=True, exist_ok=True)
        exp_id = mlflow.create_experiment(EXPERIMENT, artifact_location=art.as_uri())
    else:
        exp_id = exp.experiment_id

    with mlflow.start_run(experiment_id=exp_id, run_name=f"{state.run_id}_attempt{number}") as run:
        mlflow.set_tags({"run_id": state.run_id, "dataset": state.source_file, "stage": "agent", "task": state.task,
                         "attempt": str(number), "ok": str(out["ok"]), "planted_fault": str(planted_fault)})
        if out["ok"]:
            result = out["result"]
            for model, row in result["models"].items():
                for metric, val in row.items():
                    if isinstance(val, dict):
                        mlflow.log_metric(f"cv_{model}_{metric}", val["mean"])
                        mlflow.log_metric(f"cv_{model}_{metric}_std", val["std"])
            mlflow.log_metric("best_score", result["baseline"]["mean"])
            mlflow.log_param("best_model", result["baseline"]["model"])
        else:
            mlflow.log_text(out["error"], "agent/error.txt")
        for name in ("recipe.py", "metrics.json", "script.py"):
            if (Path(folder) / name).exists():
                mlflow.log_artifact(str(Path(folder) / name), artifact_path="agent")
        mlflow.log_artifact(str(paths.root / "plan.json"), artifact_path="agent")
        return run.info.run_id

"""The Week 2 baseline inside the REAL sandbox. Needs Docker and the image, but NOT scikit-learn on the host
(the modelling happens inside the container), so this file is kept apart from test_baseline.py."""
import numpy as np
import pandas as pd
import pytest

from sandbox.runner import docker_available, image_exists
from tools import baseline as bl

needs_docker = pytest.mark.skipif(not (docker_available() and image_exists()), reason="Docker not running or image not built")


def churn_csv(path, n=1200, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (x1 + 0.6 * x2 + rng.normal(scale=0.7, size=n) > 0.4).astype(int)
    pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)], "x1": x1.round(3), "x2": x2.round(3),
        "flag": rng.choice(["0", "1"], n), "city": rng.choice(["Kottayam", "Kochi", "Kollam"], n),
        "bill": [f"${v:,.2f}" for v in rng.normal(500, 100, n)], "churn": np.where(y == 1, "yes", "no"),
    }).to_csv(path, index=False)
    return path


@pytest.mark.docker
@needs_docker
def test_baseline_inside_the_real_sandbox(tmp_path):
    s = bl.run_baseline(churn_csv(tmp_path / "c.csv"), "churn", runs_dir=tmp_path / "runs", mlflow_log=False, memory="1g", timeout_s=300)
    assert s["ok"], s
    assert s["result"]["peak_memory_mb"] < 900 and s["result"]["baseline"]["mean"] > 0.75
    assert s["result"]["dropped_columns"] == {"customer_id": "ID-like"}


@pytest.mark.docker
@needs_docker
def test_final_run_in_the_real_sandbox_scores_and_locks_the_holdout(tmp_path):
    s = bl.run_baseline(churn_csv(tmp_path / "c.csv"), "churn", runs_dir=tmp_path / "runs", mlflow_log=False, final=True, timeout_s=300)
    assert s["ok"], s
    assert s["result"]["holdout"]["rows"] == s["rows_holdout"]
    from pathlib import Path
    from agent.state import RunPaths
    from tools.make_split import load_split
    assert load_split(RunPaths(Path(s["run_dir"])).splits_json)["holdout_used"]

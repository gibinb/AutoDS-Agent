"""Run folder and run state.

Every run gets its own folder, so runs never mix and every result can be reproduced:

  runs/<stamp>_<name>/
    input/data.csv            the ONE normalized copy of the upload (text cells). Everything downstream reads this,
                              never the original file. This is the "single front door": adding Excel later means
                              writing one reader that produces this CSV, nothing else changes.
    state.json                run state (goal, target, task, status, attempts, holdout flag, ...)
    profile.json  profile_summary.txt
    splits/splits.json        train/validation (dev) rows and the LOCKED holdout rows
    attempts/node_001_baseline/   script.py, stdout.txt, stderr.txt, metrics.json
    best/   outputs/          (filled in later weeks)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from tools.profile_dataset import load_table

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class RunPaths:
    root: Path

    @property
    def input_csv(self) -> Path:
        return self.root / "input" / "data.csv"

    @property
    def state_json(self) -> Path:
        return self.root / "state.json"

    @property
    def profile_json(self) -> Path:
        return self.root / "profile.json"

    @property
    def profile_txt(self) -> Path:
        return self.root / "profile_summary.txt"

    @property
    def splits_json(self) -> Path:
        return self.root / "splits" / "splits.json"

    def attempt_dir(self, number: int, name: str) -> Path:
        return self.root / "attempts" / f"node_{number:03d}_{name}"


@dataclass
class RunState:
    run_id: str
    created: str
    goal: str
    target: str
    source_file: str
    source_sha256: str
    n_rows: int
    n_cols: int
    task: str = ""
    status: str = "created"
    attempts: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def create_run(csv_path, target: str, goal: str = "", label: str | None = None, runs_dir: Path | None = None):
    """Create the folder, write the normalized CSV copy and the first state. Returns (RunPaths, RunState)."""
    csv_path = Path(csv_path)
    df, _meta = load_table(csv_path)               # raises a clear error for unsupported file types
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Columns: {list(df.columns)}")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (label or csv_path.stem))
    base = Path(runs_dir) if runs_dir else ROOT / "runs"
    root = base / f"{stamp}_{safe}"
    n = 1
    while root.exists():                           # two runs in the same second
        n += 1
        root = base / f"{stamp}_{safe}_{n}"
    paths = RunPaths(root)
    for sub in ("input", "splits", "attempts", "best", "outputs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.input_csv, index=False, encoding="utf-8")
    state = RunState(
        run_id=root.name,
        created=datetime.now().isoformat(timespec="seconds"),
        goal=goal,
        target=target,
        source_file=csv_path.name,
        source_sha256=_sha256(csv_path),
        n_rows=int(len(df)),
        n_cols=int(df.shape[1]),
    )
    save_state(paths, state)
    return paths, state


def save_state(paths: RunPaths, state: RunState) -> None:
    paths.state_json.write_text(json.dumps(asdict(state), indent=2), encoding="utf-8")


def load_state(paths: RunPaths) -> RunState:
    return RunState(**json.loads(paths.state_json.read_text(encoding="utf-8")))

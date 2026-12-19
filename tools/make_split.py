"""Split the rows into DEV (train + validation, used for cross-validation) and a LOCKED HOLDOUT.

Rules this tool enforces (they are the foundation of the "trustworthy" claim):
  * The split is made BEFORE any fitting or feature work, once per run, and saved to disk (splits.json).
  * The holdout is touched exactly once, at the very end. `mark_holdout_used` raises on a second use.
  * Classification is stratified (every class appears in both parts when it has 2+ rows); regression is stratified
    on quantile bins of the target so both parts have the same distribution.
  * Optional group-aware mode keeps all rows of one group (for example one customer) on the same side.
  * Rows whose target is missing are excluded from both parts (and listed).

Works on the HOST with only pandas and numpy (no scikit-learn needed). Row identity = row position in input/data.csv.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tools.profile_dataset import PLACEHOLDERS


class HoldoutAlreadyUsed(RuntimeError):
    """The holdout can be evaluated only once per split."""


def _missing_mask(y: pd.Series) -> np.ndarray:
    t = y.astype("string").str.strip()
    return t.isna().to_numpy() | t.str.lower().isin(PLACEHOLDERS).to_numpy()


def _strata(y: pd.Series, task: str, valid: np.ndarray, n_bins: int) -> np.ndarray:
    """Stratum label for each valid row (as strings)."""
    t = y.astype("string").str.strip()
    if task == "classification":
        return t[valid].to_numpy(dtype=object)
    x = pd.to_numeric(t[valid], errors="coerce")
    try:
        bins = pd.qcut(x, q=min(n_bins, max(2, int(x.nunique()))), duplicates="drop", labels=False)
        return bins.astype(str).to_numpy(dtype=object)
    except ValueError:
        return np.zeros(int(valid.sum()), dtype=object)


def make_split(
    y,
    task: str,
    holdout_frac: float = 0.2,
    seed: int = 0,
    groups=None,
    n_bins: int = 10,
) -> dict:
    """Return a split dict with dev_idx, holdout_idx and bookkeeping. `y` is any sequence (text or numbers)."""
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'")
    if not 0.0 < holdout_frac < 0.5:
        raise ValueError("holdout_frac must be between 0 and 0.5")
    y = pd.Series(list(y)).reset_index(drop=True)
    n = len(y)
    miss = _missing_mask(y)
    valid = ~miss
    pos = np.flatnonzero(valid)
    if len(pos) < 10:
        raise ValueError("Need at least 10 rows with a target value to make a split")
    rng = np.random.default_rng(seed)
    holdout: list[int] = []

    if groups is not None:
        g = pd.Series(list(groups)).reset_index(drop=True).astype("string").fillna("<NA>").to_numpy()
        gv = g[pos]
        uniq = np.unique(gv)
        rng.shuffle(uniq)
        want = holdout_frac * len(pos)
        taken = 0
        sizes = pd.Series(gv).value_counts()
        chosen = set()
        for u in uniq:
            if taken >= want:
                break
            chosen.add(u)
            taken += int(sizes[u])
        holdout = [int(p) for p, gg in zip(pos, gv) if gg in chosen]
    else:
        strata = _strata(y, task, valid, n_bins)
        for s in pd.unique(strata):
            members = pos[strata == s]
            members = members.copy()
            rng.shuffle(members)
            if len(members) < 2:
                continue                                   # a single row stays in dev
            k = int(round(holdout_frac * len(members)))
            k = min(max(k, 1), len(members) - 1)
            holdout.extend(int(m) for m in members[:k])

    hold_set = set(holdout)
    dev = [int(p) for p in pos if int(p) not in hold_set]
    holdout = sorted(hold_set)
    split = {
        "version": 1,
        "task": task,
        "seed": int(seed),
        "holdout_frac": holdout_frac,
        "grouped": groups is not None,
        "n_rows": int(n),
        "excluded_missing_target_idx": [int(i) for i in np.flatnonzero(miss)],
        "dev_idx": dev,
        "holdout_idx": holdout,
        "holdout_used": False,
        "holdout_used_at": None,
    }
    if task == "classification":
        t = y.astype("string").str.strip()
        split["class_counts"] = {
            "dev": {str(k): int(v) for k, v in t.iloc[dev].value_counts().items()},
            "holdout": {str(k): int(v) for k, v in t.iloc[holdout].value_counts().items()},
        }
    return split


def save_split(path, split: dict, extra: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = dict(split)
    if extra:
        body.update(extra)
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def load_split(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mark_holdout_used(path) -> dict:
    """Call this at the moment the holdout is evaluated. A second call raises HoldoutAlreadyUsed."""
    path = Path(path)
    split = load_split(path)
    if split.get("holdout_used"):
        raise HoldoutAlreadyUsed(
            f"The holdout of this split was already evaluated at {split.get('holdout_used_at')}. "
            "Evaluating it again would make the score optimistic. Start a new run (new split) instead.")
    split["holdout_used"] = True
    split["holdout_used_at"] = datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(split), encoding="utf-8")
    return split


def assert_holdout_unused(path) -> None:
    if load_split(path).get("holdout_used"):
        raise HoldoutAlreadyUsed("This run's holdout was already evaluated. Start a new run for a new split.")

"""Planted-failure generator. No LLM inside.

Takes a CLEAN table and damages it in known, logged ways, so that "did the agent notice?" can be scored
against ground truth. Used for the evaluation (Weeks 5, 7, 9) and to test the profiler right now.

What it can plant (each is an "op"):
  numeric_text   numbers stored as text with currency symbols and thousands separators  ($1,234.50)
  label_case     the same category written in different cases (Male / MALE / male)
  typos          misspelt category values (not detectable by the profiler; the Planner/Coder must catch them)
  outliers       extreme values far outside the normal range
  mixed_dates    one date column written in several formats (not scored: profiler only sees "datetime_like")
  missing        blank cells (random, never in the target)
  placeholders   N/A, -, ?, unknown, null written instead of a value
  duplicates     repeated rows
  leak           columns that give the answer away: exact copy, one-to-one recoding, 99% proxy (or a scaled copy for regression)
  constant_column  a column with one value
  id_column      a unique row id (OFF by default: with an id, appended duplicates are no longer duplicates)

The target column is never altered. Same seed -> same damage.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.profile_dataset import PLACEHOLDERS

LEVELS = {
    "light":  dict(missing=0.03, placeholders=0.05, duplicates=0.01, label_case=0.10, typos=0.02, numeric_text=0.20, outliers=0.005, mixed_dates=0.30),
    "medium": dict(missing=0.08, placeholders=0.08, duplicates=0.03, label_case=0.20, typos=0.04, numeric_text=0.35, outliers=0.010, mixed_dates=0.40),
    "heavy":  dict(missing=0.20, placeholders=0.12, duplicates=0.08, label_case=0.35, typos=0.08, numeric_text=0.60, outliers=0.020, mixed_dates=0.60),
}
DEFAULT_OPS = ["numeric_text", "label_case", "typos", "outliers", "mixed_dates", "missing", "placeholders",
               "duplicates", "leak", "constant_column"]
ALL_OPS = DEFAULT_OPS + ["id_column"]
TOKENS = ["N/A", "-", "?", "unknown", "null"]


def _num(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.strip()
    return pd.to_numeric(t.mask(t == ""), errors="coerce")


def _is_numeric_feature(s: pd.Series) -> bool:
    x = _num(s)
    nonblank = (s.astype("string").str.strip() != "").sum()
    return nonblank > 0 and x.notna().sum() / nonblank >= 0.9 and x.nunique() > 10


def _is_category_feature(s: pd.Series) -> bool:
    t = s.astype("string").str.strip()
    t = t[t != ""]
    if len(t) == 0 or not (2 <= t.nunique() <= 20):
        return False
    numeric_share = pd.to_numeric(t, errors="coerce").notna().mean()
    return numeric_share < 0.5 and bool((t.str.lower() != t.str.upper()).any())


def _pick(rng, cols: list[str], k: int) -> list[str]:
    if not cols:
        return []
    k = min(k, len(cols))
    return sorted(rng.choice(cols, size=k, replace=False).tolist())


def _date_column(s: pd.Series) -> bool:
    t = s.astype("string").str.strip()
    t = t[t != ""]
    if len(t) < 10 or pd.to_numeric(t, errors="coerce").notna().mean() > 0.5:
        return False
    parsed = pd.to_datetime(t.head(200), errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.9


def _iqr_outliers(x: pd.Series) -> int:
    """Same rule as the profiler: outside 1.5 x IQR."""
    x = x.dropna().astype(float)
    if len(x) < 4:
        return 0
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    return int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0


def _token_count(s: pd.Series) -> int:
    t = s.astype("string").str.strip().str.lower()
    return int(t.isin(PLACEHOLDERS - {""}).sum())


def _sample(rng, idx, size: int):
    return rng.choice(idx, size=min(len(idx), size), replace=False)


def _typo(v: str, rng) -> str:
    v = str(v)
    if len(v) < 4:
        return v
    i = int(rng.integers(1, len(v) - 1))
    out = v[:i] + v[i + 1:] if rng.random() < 0.5 else v[:i] + v[i + 1] + v[i] + v[i + 2:]
    return out if out != v else v[:-1]


def damage(df: pd.DataFrame, target: str, ops: list[str] | None = None, level: str = "medium", seed: int = 0):
    """Return (damaged_df, log). `df` should hold text cells (as load_table returns)."""
    if level not in LEVELS:
        raise ValueError(f"level must be one of {list(LEVELS)}")
    if target not in df.columns:
        raise ValueError(f"target '{target}' not found")
    ops = list(DEFAULT_OPS if ops is None else ops)
    bad = [o for o in ops if o not in ALL_OPS]
    if bad:
        raise ValueError(f"unknown ops {bad}; choose from {ALL_OPS}")
    f = LEVELS[level]
    rng = np.random.default_rng(seed)
    d = df.copy().astype("object")
    n = len(d)
    feats = [c for c in d.columns if c != target]
    log: dict = {"seed": seed, "level": level, "target": target, "rows_before": int(n),
                 "ops_applied": [], "ops_skipped": {}, "injected": {}}
    inj = log["injected"]
    used_numeric: set[str] = set()
    used_cat: set[str] = set()
    numeric_feats = [c for c in feats if _is_numeric_feature(d[c])]   # decided before any damage

    def nonblank_idx(c):
        return np.flatnonzero((d[c].astype("string").str.strip() != "").to_numpy())

    if "numeric_text" in ops:
        cols = _pick(rng, numeric_feats, min(2, max(1, len(numeric_feats) - 1)))   # leave one column for the outliers op
        cells = 0
        for c in cols:
            idx = nonblank_idx(c)
            chosen = _sample(rng, idx, max(5, int(f["numeric_text"] * len(idx))))
            x = _num(d[c])
            for i in chosen:
                if pd.notna(x.iloc[i]):
                    d.iat[i, d.columns.get_loc(c)] = f"${float(x.iloc[i]):,.2f}"
                    cells += 1
            used_numeric.add(c)
        if cols:
            inj["numeric_as_text"] = {"columns": cols, "cells": cells}
            log["ops_applied"].append("numeric_text")
        else:
            log["ops_skipped"]["numeric_text"] = "no numeric feature column found"

    if "label_case" in ops:
        cols = _pick(rng, [c for c in feats if _is_category_feature(d[c])], 2)
        cells, done = 0, []
        for c in cols:
            idx = nonblank_idx(c)
            chosen = _sample(rng, idx, max(5, int(f["label_case"] * len(idx))))
            col_i, changed = d.columns.get_loc(c), 0
            for i in chosen:
                v = str(d.iat[i, col_i])
                new = v.upper() if rng.random() < 0.5 else v.lower()
                if new != v:
                    d.iat[i, col_i] = new
                    changed += 1
            if changed and d[c].astype("string").str.strip().str.lower().nunique() < d[c].astype("string").str.strip().nunique():
                done.append(c)
                cells += changed
                used_cat.add(c)
        if done:
            inj["inconsistent_labels"] = {"columns": done, "cells": cells}
            log["ops_applied"].append("label_case")
        else:
            log["ops_skipped"]["label_case"] = "no text category column found"

    if "typos" in ops:
        pool = [c for c in feats if _is_category_feature(d[c]) and c not in used_cat]
        pool = pool or [c for c in feats if _is_category_feature(d[c])]
        cols = _pick(rng, pool, 2)
        cells = 0
        for c in cols:
            idx = nonblank_idx(c)
            chosen = _sample(rng, idx, max(3, int(f["typos"] * len(idx))))
            col_i = d.columns.get_loc(c)
            for i in chosen:
                v = str(d.iat[i, col_i])
                new = _typo(v, rng)
                if new != v:
                    d.iat[i, col_i] = new
                    cells += 1
        if cells:
            inj["typos"] = {"columns": cols, "cells": cells}
            log["ops_applied"].append("typos")
        else:
            log["ops_skipped"]["typos"] = "no category column with values of 4+ characters"

    if "mixed_dates" in ops:
        cols = [c for c in feats if _date_column(d[c])][:1]
        if cols:
            c = cols[0]
            idx = nonblank_idx(c)
            chosen = _sample(rng, idx, max(5, int(f["mixed_dates"] * len(idx))))
            fmts = ["%d-%m-%Y", "%Y/%m/%d", "%d %b %Y"]
            col_i, cells = d.columns.get_loc(c), 0
            for i in chosen:
                ts = pd.to_datetime(str(d.iat[i, col_i]), errors="coerce", format="mixed")
                if pd.notna(ts):
                    d.iat[i, col_i] = ts.strftime(fmts[int(rng.integers(len(fmts)))])
                    cells += 1
            inj["mixed_dates"] = {"columns": cols, "cells": cells}
            log["ops_applied"].append("mixed_dates")
        else:
            log["ops_skipped"]["mixed_dates"] = "no date column found"

    if "missing" in ops:
        mask = rng.random((n, len(feats))) < f["missing"]
        cells, per_col = 0, []
        for j, c in enumerate(feats):
            col_i = d.columns.get_loc(c)
            was = (d[c].astype("string").str.strip() != "").to_numpy()
            hit = mask[:, j] & was
            if hit.any():
                d.iloc[np.flatnonzero(hit), col_i] = ""
                cells += int(hit.sum())
                per_col.append(c)
        inj["missing"] = {"columns": per_col, "cells": cells}
        log["ops_applied"].append("missing")

    if "placeholders" in ops:
        cols = _pick(rng, feats, 3)
        cells, done, per_col = 0, [], {}
        for c in cols:
            idx = nonblank_idx(c)
            if len(idx) < 5:
                continue
            before = _token_count(d[c])
            chosen = _sample(rng, idx, max(5, int(f["placeholders"] * len(idx))))
            col_i = d.columns.get_loc(c)
            for i in chosen:
                d.iat[i, col_i] = TOKENS[int(rng.integers(len(TOKENS)))]
            per_col[c] = {"before": before, "injected": int(len(chosen))}
            cells += len(chosen)
            done.append(c)
        if done:
            inj["placeholders"] = {"columns": done, "cells": cells, "per_column": per_col}
            log["ops_applied"].append("placeholders")

    if "outliers" in ops:
        # Runs AFTER missing/placeholders so later steps cannot overwrite the planted values,
        # and only touches cells that currently hold real numbers.
        pool = [c for c in numeric_feats if c not in used_numeric]
        pool = [c for c in pool if (_num(d[c]).quantile(0.75) - _num(d[c]).quantile(0.25)) > 0]
        cols = _pick(rng, pool, 2)
        cells, per_col = 0, {}
        for c in cols:
            x = _num(d[c])
            hi, lo = float(x.max()), float(x.min())
            idx = np.flatnonzero(x.notna().to_numpy())
            chosen = _sample(rng, idx, max(3, int(f["outliers"] * len(idx))))
            col_i = d.columns.get_loc(c)
            before = _iqr_outliers(x)
            planted = []
            for j, i in enumerate(chosen):
                v = round(hi + (10 + j) * (hi - lo + 1), 3)
                d.iat[i, col_i] = str(v)
                planted.append(v)
            per_col[c] = {"before": before, "injected": int(len(chosen)), "planted_max": max(planted)}
            cells += len(chosen)
            used_numeric.add(c)
        if cols:
            inj["outliers"] = {"columns": cols, "cells": cells, "per_column": per_col}
            log["ops_applied"].append("outliers")
        else:
            log["ops_skipped"]["outliers"] = "no suitable numeric column"

    if "leak" in ops:
        # Built before the duplicates op, so copied rows keep identical leak values and stay true duplicates.
        tv = d[target]
        nn = len(d)
        tnum = _num(tv)
        leaks = []
        nonblank_t = int((tv.astype("string").str.strip() != "").sum())
        if nonblank_t and tnum.notna().sum() >= 0.9 * nonblank_t and tnum.nunique() > 20:   # regression target (may contain blanks)
            d[f"{target}_scaled"] = (tnum * 1.0001).round(4).astype("string").fillna("")
            leaks.append({"column": f"{target}_scaled", "kind": "is numerically almost identical to"})
        else:                                                              # classification target
            d[f"{target}_copy"] = tv
            leaks.append({"column": f"{target}_copy", "kind": "is an exact copy of"})
            codes, uniques = pd.factorize(tv.astype("string").fillna(""))
            d[f"{target}_code"] = [f"code_{c}" for c in codes]
            leaks.append({"column": f"{target}_code", "kind": "is a one-to-one recoding of"})
            proxy = tv.astype("string").fillna("").to_numpy().copy()
            flips = max(1, int(0.01 * nn))
            vals = list(pd.unique(proxy))
            for i in rng.choice(nn, size=flips, replace=False):
                others = [v for v in vals if v != proxy[i]] or vals
                proxy[i] = others[int(rng.integers(len(others)))]
            d[f"{target}_proxy"] = proxy
            leaks.append({"column": f"{target}_proxy", "kind": "almost determines"})
        inj["leaks"] = leaks
        log["ops_applied"].append("leak")

    if "duplicates" in ops:
        k = max(1, int(f["duplicates"] * n))
        before = int(d.duplicated().sum())        # earlier damage can change which original rows are identical
        src = rng.choice(len(d), size=k, replace=True)
        d = pd.concat([d, d.iloc[src]], ignore_index=True)
        d = d.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        inj["duplicates"] = {"rows": int(k), "duplicates_before": before}
        log["ops_applied"].append("duplicates")

    if "constant_column" in ops:
        d["const_flag"] = "1"
        inj["constant_column"] = ["const_flag"]
        log["ops_applied"].append("constant_column")

    if "id_column" in ops:
        d.insert(0, "row_id", [str(i + 1) for i in range(len(d))])
        inj["id_column"] = ["row_id"]
        log["ops_applied"].append("id_column")

    log["rows_after"] = int(len(d))
    log["undetectable_by_profiler"] = [o for o in ("typos", "mixed_dates") if o in log["ops_applied"]]
    return d, log


def score_detection(profile: dict, log: dict, original_profile: dict | None = None) -> dict:
    """How many of the planted problems does the damaged table's profile reveal? (profile = profile_dataframe(..., target))"""
    cols = {c["name"]: c for c in profile["columns"]}
    missing_col: dict = {}
    inj = log["injected"]
    items = []

    def add(problem, column, ok):
        items.append({"problem": problem, "column": column, "detected": bool(ok)})

    for c in inj.get("numeric_as_text", {}).get("columns", []):
        add("numbers stored as text", c, cols.get(c, missing_col).get("kind") == "numeric_as_text")
    for c in inj.get("inconsistent_labels", {}).get("columns", []):
        add("inconsistent labels", c, bool(cols.get(c, missing_col).get("inconsistent_labels")))
    for c, v in inj.get("placeholders", {}).get("per_column", {}).items():
        add("placeholder tokens", c, cols.get(c, missing_col).get("placeholder_tokens", 0) >= v["before"] + v["injected"])
    # Outliers count as detected when the profile shows the planted extreme value (max) AND counts at least
    # as many IQR outliers as were planted. (The original outlier count is not used: planting extreme values
    # moves the quartiles, so borderline original outliers can drop out of the count.)
    for c, v in inj.get("outliers", {}).get("per_column", {}).items():
        seen_max = cols.get(c, missing_col).get("max")
        ok = seen_max is not None and seen_max >= v["planted_max"] * 0.999 and cols.get(c, missing_col).get("outliers_iqr", 0) >= v["injected"]
        add("outliers", c, ok)
    not_scored = []
    if "duplicates" in inj:
        if "id_column" in inj:
            not_scored.append("duplicates (an ID column makes every row unique)")
        else:
            d_ = inj["duplicates"]
            add("duplicate rows", "(rows)", profile["duplicate_rows"] >= d_["duplicates_before"] + d_["rows"])
    flagged = {r["column"] for r in profile.get("relations", {}).get("target_leaks", [])}
    for r in inj.get("leaks", []):
        add(f"target leak ({r['kind']})", r["column"], r["column"] in flagged)
    for c in inj.get("constant_column", []):
        add("constant column", c, cols.get(c, missing_col).get("kind") == "constant")
    for c in inj.get("id_column", []):
        add("ID column", c, cols.get(c, missing_col).get("kind") == "id_like")

    detected = sum(i["detected"] for i in items)
    return {
        "detected": detected,
        "total": len(items),
        "rate": round(detected / len(items), 3) if items else None,
        "items": items,
        "not_scored": log.get("undetectable_by_profiler", []) + not_scored + (["missing (always visible)"] if "missing" in inj else []),
    }


def write_damaged(df: pd.DataFrame, log: dict, out_csv: str | Path) -> Path:
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    out.with_suffix(".damage_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    return out

"""Deterministic dataset profiler. No LLM inside, so it is cheap, testable and never makes things up.

The Planner later receives `summarize_for_llm(profile)`: a short text, never raw rows.
"""
from __future__ import annotations

import csv
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PLACEHOLDERS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "unknown", "missing", "#n/a", "nil"}
ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


def _py(x):
    """Make numpy/pandas values JSON friendly."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) else round(float(x), 4)
    if isinstance(x, float):
        return None if np.isnan(x) else round(x, 4)
    return x


def load_table(path: str | Path, nrows: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Load CSV/TSV/TXT with encoding and delimiter detection. (Excel comes later.)"""
    path = Path(path)
    if path.suffix.lower() not in {".csv", ".tsv", ".txt"}:
        raise ValueError(f"Unsupported file type '{path.suffix}'. Supported for now: .csv, .tsv, .txt")
    last_err: Exception | None = None
    for enc in ENCODINGS:
        try:
            with open(path, encoding=enc, newline="") as f:
                sample = f.read(50_000)
            try:
                delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                delim = "\t" if path.suffix.lower() == ".tsv" else ","
            # Read everything as text first; type decisions are made by the profiler.
            df = pd.read_csv(path, sep=delim, encoding=enc, dtype=str, keep_default_na=False, nrows=nrows)
            return df, {"encoding": enc, "delimiter": delim}
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"Could not decode {path.name}: {last_err}")


def _clean_text(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.strip()
    return t.mask(t.str.lower().isin(PLACEHOLDERS))


def _to_numeric_text(t: pd.Series) -> pd.Series:
    cleaned = t.str.replace(r"[,\s$€£₹%]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _norm_label(v: str) -> str:
    return re.sub(r"\s+", " ", v.strip().lower())


def _profile_column(name: str, raw: pd.Series, n_rows: int) -> dict:
    col: dict = {"name": name}
    if pd.api.types.is_bool_dtype(raw):
        t = raw.astype("string")
    elif pd.api.types.is_numeric_dtype(raw):
        t = raw.astype("string")
    else:
        t = _clean_text(raw)
    # Count explicit tokens like "N/A", "-", "?" (blank cells are normal missing values, not tokens).
    tokens = PLACEHOLDERS - {""}
    placeholders = (
        0
        if pd.api.types.is_numeric_dtype(raw)
        else int(raw.astype("string").str.strip().str.lower().isin(tokens).sum())
    )
    non_null = t.dropna()
    missing = n_rows - len(non_null)
    col["missing"] = int(missing)
    col["missing_pct"] = round(100 * missing / max(n_rows, 1), 2)
    col["placeholder_tokens"] = placeholders  # N/A, -, ? etc. treated as missing
    col["n_unique"] = int(non_null.nunique())

    if len(non_null) == 0:
        col["kind"] = "empty"
        return col

    # Plain numbers parse directly. Numbers that need cleaning (1,200 / $5 / 12%) are "numeric_as_text".
    plain = pd.to_numeric(non_null, errors="coerce")
    nums, kind = None, None
    if float(plain.notna().mean()) >= 0.9:
        nums, kind = plain, "numeric"
    else:
        cleaned = _to_numeric_text(non_null)
        if float(cleaned.notna().mean()) >= 0.9:
            nums, kind = cleaned, "numeric_as_text"
    if nums is not None:
        s = nums.dropna().astype(float)
        col["kind"] = kind
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        col.update(
            min=_py(s.min()), max=_py(s.max()), mean=_py(s.mean()), median=_py(s.median()),
            std=_py(s.std()), skew=_py(s.skew()) if len(s) > 2 else None,
            outliers_iqr=out, bad_numeric_values=int(nums.isna().sum()),
        )
        if col["n_unique"] <= 1:
            col["kind"] = "constant"
        elif col["n_unique"] >= 0.95 * len(non_null) and len(non_null) > 20 and (s % 1 == 0).all():
            col["kind"] = "id_like"
        return col

    sample = non_null.sample(min(200, len(non_null)), random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    if float(parsed.notna().mean()) >= 0.9:
        col["kind"] = "datetime_like"
        return col

    uniq_ratio = col["n_unique"] / max(len(non_null), 1)
    if col["n_unique"] <= 1:
        col["kind"] = "constant"
    elif uniq_ratio >= 0.95 and len(non_null) > 20:
        col["kind"] = "id_like"
    elif col["n_unique"] <= max(20, 0.05 * len(non_null)):
        col["kind"] = "categorical"
    else:
        col["kind"] = "text_high_cardinality"

    top = non_null.value_counts().head(5)
    col["top_values"] = {str(k)[:40]: int(v) for k, v in top.items()}
    if col["kind"] == "categorical":
        groups: dict[str, set[str]] = {}
        for v in non_null.unique():
            groups.setdefault(_norm_label(str(v)), set()).add(str(v))
        merged = [sorted(g) for g in groups.values() if len(g) > 1]
        if merged:
            col["inconsistent_labels"] = merged[:5]
    return col


def profile_dataframe(df: pd.DataFrame, target: str | None = None) -> dict:
    n_rows, n_cols = df.shape
    p: dict = {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": [_profile_column(c, df[c], n_rows) for c in df.columns],
        "warnings": [],
    }
    w = p["warnings"]
    if p["duplicate_rows"]:
        w.append(f"{p['duplicate_rows']} duplicate rows")
    for c in p["columns"]:
        n = c["name"]
        if c.get("missing_pct", 0) >= 40:
            w.append(f"'{n}' is {c['missing_pct']}% missing")
        if c["kind"] == "constant":
            w.append(f"'{n}' is constant (useless)")
        if c["kind"] == "id_like":
            w.append(f"'{n}' looks like an ID (do not use as a feature)")
        if c["kind"] == "numeric_as_text":
            w.append(f"'{n}' holds numbers stored as text")
        if c.get("placeholder_tokens"):
            w.append(f"'{n}' uses placeholder tokens for missing ({c['placeholder_tokens']} cells)")
        if c.get("inconsistent_labels"):
            w.append(f"'{n}' has inconsistent labels, e.g. {c['inconsistent_labels'][0]}")
        if c.get("outliers_iqr", 0) > max(3, 0.05 * n_rows):
            w.append(f"'{n}' has many outliers ({c['outliers_iqr']})")

    if target:
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found. Columns: {list(df.columns)}")
        tcol = next(c for c in p["columns"] if c["name"] == target)
        t = _clean_text(df[target])
        info: dict = {"name": target, "missing": int(t.isna().sum())}
        numeric_target = tcol["kind"] in ("numeric", "numeric_as_text")
        if numeric_target and tcol["n_unique"] > 20:
            info["task"] = "regression"
        else:
            info["task"] = "classification"
            counts = t.dropna().value_counts()
            info["class_counts"] = {str(k): int(v) for k, v in counts.items()}
            if len(counts) > 1:
                info["minority_share_pct"] = round(100 * counts.min() / counts.sum(), 2)
                if info["minority_share_pct"] < 10:
                    w.append(f"target is imbalanced (smallest class {info['minority_share_pct']}%)")
        if info["missing"]:
            w.append(f"target '{target}' has {info['missing']} missing values")
        p["target"] = info
    return p


def profile_file(path: str | Path, target: str | None = None) -> dict:
    df, meta = load_table(path)
    p = profile_dataframe(df, target)
    p["file"] = {"name": Path(path).name, **meta}
    return p


def summarize_for_llm(p: dict, max_chars: int = 6000) -> str:
    """Compact text for prompts. Never includes raw rows."""
    lines = [f"Rows: {p['n_rows']}, columns: {p['n_cols']}, duplicate rows: {p['duplicate_rows']}"]
    if "target" in p:
        t = p["target"]
        extra = f", classes: {t['class_counts']}" if "class_counts" in t else ""
        lines.append(f"Target: {t['name']} ({t['task']}){extra}")
    if p["warnings"]:
        lines.append("Warnings:")
        lines += [f"- {x}" for x in p["warnings"]]
    lines.append("Columns (name | kind | missing% | details):")
    for c in p["columns"]:
        if c["kind"].startswith("numeric"):
            d = f"min {c.get('min')}, max {c.get('max')}, mean {c.get('mean')}, outliers {c.get('outliers_iqr')}"
        elif "top_values" in c:
            d = f"{c['n_unique']} unique, top: {c['top_values']}"
        else:
            d = f"{c['n_unique']} unique"
        lines.append(f"{c['name']} | {c['kind']} | {c['missing_pct']}% | {d}")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...[truncated]"
    return text

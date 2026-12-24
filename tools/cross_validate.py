"""Baseline modelling library. It runs INSIDE the sandbox (and in tests on the host).

IMPORTANT: this file is self-contained on purpose. The host pastes its full text into the script that the sandbox
runs (see tools/baseline.py), so it must not import anything from this project: only the standard library,
pandas, numpy, scikit-learn and lightgbm.

What `run_job(cfg)` does
  1. reads input/data.csv (all cells as text) and splits.json (dev rows and the LOCKED holdout rows),
  2. cleans the table with simple, fixed rules (every fitted step lives inside a scikit-learn Pipeline, so nothing
     is learned from validation folds or from the holdout),
  3. cross-validates a dummy floor, a linear model and LightGBM on the DEV rows only,
  4. only if cfg["final"] is true: fits the best model on all DEV rows and scores the holdout ONCE,
  5. returns one JSON-friendly dict (also written to /output/metrics.json by the caller).
"""
import json
import os
import sys
import time
import warnings

import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "unknown", "missing", "#n/a", "nil"}
# Built from code points: the regex engines of Python's `re` and of Arrow (used by pandas when pyarrow is installed)
# do not accept the same escape sequences, but both accept literal characters.
SYMBOLS = "[,\\s$" + chr(0x20B9) + chr(0x20AC) + chr(0xA3) + "%]"
MAX_CATEGORIES = 50


def peak_memory_mb():
    """Peak memory of this process in MB, or None where the `resource` module does not exist (Windows hosts).
    Inside the sandbox (Linux) it is always available."""
    try:
        import resource
    except ImportError:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def clean_text(s):
    t = s.astype("string").str.strip()
    return t.mask(t.str.lower().isin(TOKENS))


def _obj(s):
    """object column with np.nan for missing (what scikit-learn's imputers expect)."""
    return s.astype(object).where(s.notna(), np.nan)


def _looks_like_dates(nn):
    plain = pd.to_numeric(nn, errors="coerce")
    if plain.notna().mean() >= 0.5:
        return False
    sample = nn.sample(min(200, len(nn)), random_state=0)
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.9


def prepare_table(raw, target, drop=()):
    """Fixed cleaning rules. Returns (X, y_clean, info). X keeps every row of `raw` (rows are selected later)."""
    drop = [c for c in drop if c in raw.columns and c != target]
    info = {"dropped_columns": {}, "dropped_by_user": drop, "numeric": [], "categorical": [],
            "numeric_as_text": [], "coded_categorical": []}
    df = pd.DataFrame({c: clean_text(raw[c]) for c in raw.columns if c not in drop})
    feats = {}
    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        nn = s.dropna()
        if len(nn) == 0 or nn.nunique() <= 1:
            info["dropped_columns"][c] = "empty or constant"
            continue
        plain = pd.to_numeric(nn, errors="coerce")
        stripped = nn.str.replace(SYMBOLS, "", regex=True)
        cleaned = pd.to_numeric(stripped, errors="coerce")
        x, kind = None, None
        if plain.notna().mean() >= 0.9:
            x, kind = pd.to_numeric(s, errors="coerce"), "numeric"
        elif cleaned.notna().mean() >= 0.9:
            x, kind = pd.to_numeric(s.str.replace(SYMBOLS, "", regex=True), errors="coerce"), "numeric_as_text"
        if x is not None:
            xn = x.dropna()
            whole = bool((xn % 1 == 0).all())
            if xn.nunique() >= 0.95 * len(xn) and len(xn) > 20 and whole:
                info["dropped_columns"][c] = "ID-like"
                continue
            if whole and xn.nunique() <= 10 and xn.nunique() <= 0.5 * len(xn):
                codes = x.round().astype("Int64").astype("string")      # 0/1 flags and small counts act like categories
                feats[c] = _obj(codes)
                info["categorical"].append(c)
                info["coded_categorical"].append(c)
                continue
            feats[c] = x.astype(float)
            info["numeric"].append(c)
            if kind == "numeric_as_text":
                info["numeric_as_text"].append(c)
            continue
        if _looks_like_dates(nn):
            info["dropped_columns"][c] = "date column (dates become features in a later week)"
            continue
        if nn.nunique() >= 0.95 * len(nn) and len(nn) > 20:
            info["dropped_columns"][c] = "ID-like"
            continue
        if nn.nunique() > MAX_CATEGORIES:
            info["dropped_columns"][c] = f"too many distinct values (>{MAX_CATEGORIES})"
            continue
        feats[c] = _obj(s)
        info["categorical"].append(c)
    X = pd.DataFrame(feats) if feats else pd.DataFrame(index=df.index)
    return X, df[target], info


def prepare_target(y_clean, task):
    """Returns (y as numbers aligned with y_clean, classes or None, valid mask)."""
    if task == "regression":
        y = pd.to_numeric(y_clean.str.replace(SYMBOLS, "", regex=True), errors="coerce")
        return y.to_numpy(dtype=float), None, y.notna().to_numpy()
    valid = y_clean.notna().to_numpy()
    le = LabelEncoder()
    codes = np.full(len(y_clean), -1)
    codes[valid] = le.fit_transform(y_clean[valid].astype(str))
    return codes, [str(c) for c in le.classes_], valid


def _preprocessor(num_cols, cat_cols, scale):
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    parts = []
    if num_cols:
        parts.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols))
    return ColumnTransformer(parts)


def make_models(task, num_cols, cat_cols, seed):
    if task == "regression":
        return {
            "dummy_mean": DummyRegressor(),
            "ridge": Pipeline([("pre", _preprocessor(num_cols, cat_cols, True)), ("m", Ridge(alpha=1.0))]),
            "lightgbm": Pipeline([("pre", _preprocessor(num_cols, cat_cols, False)),
                                  ("m", LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=seed, verbose=-1, n_jobs=2))]),
        }
    return {
        "dummy_majority": DummyClassifier(strategy="most_frequent"),
        "logistic": Pipeline([("pre", _preprocessor(num_cols, cat_cols, True)), ("m", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "lightgbm": Pipeline([("pre", _preprocessor(num_cols, cat_cols, False)),
                              ("m", LGBMClassifier(class_weight="balanced", n_estimators=200, learning_rate=0.05, random_state=seed, verbose=-1, n_jobs=2))]),
    }


def scoring_for(task, n_classes):
    if task == "regression":
        return {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}, "r2"
    if n_classes == 2:
        return {"roc_auc": "roc_auc", "f1": "f1", "recall": "recall", "precision": "precision", "accuracy": "accuracy"}, "roc_auc"
    return {"accuracy": "accuracy", "f1_macro": "f1_macro"}, "f1_macro"


def holdout_metrics(model, X, y, task, n_classes):
    pred = model.predict(X)
    if task == "regression":
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        return {"r2": round(float(r2_score(y, pred)), 4), "rmse": round(rmse, 4), "mae": round(float(mean_absolute_error(y, pred)), 4)}
    if n_classes == 2:
        proba = model.predict_proba(X)[:, 1]
        return {"roc_auc": round(float(roc_auc_score(y, proba)), 4), "f1": round(float(f1_score(y, pred)), 4),
                "recall": round(float(recall_score(y, pred)), 4), "precision": round(float(precision_score(y, pred, zero_division=0)), 4), "accuracy": round(float(accuracy_score(y, pred)), 4)}
    return {"accuracy": round(float(accuracy_score(y, pred)), 4), "f1_macro": round(float(f1_score(y, pred, average="macro")), 4)}


def run_job(cfg, model_factory=None):
    t_all = time.time()
    raw = pd.read_csv(cfg["data_csv"], dtype=str, keep_default_na=False, encoding="utf-8", encoding_errors="replace")
    splits = json.load(open(cfg["splits_json"], encoding="utf-8"))
    target, task, seed = cfg["target"], cfg["task"], int(cfg.get("seed", 0))
    if target not in raw.columns:
        return {"error": "target not found", "columns": list(raw.columns)}
    X, y_clean, info = prepare_table(raw, target, cfg.get("drop") or ())
    y, classes, valid = prepare_target(y_clean, task)
    dev = [i for i in splits["dev_idx"] if valid[i]]
    hold = [i for i in splits["holdout_idx"] if valid[i]]
    n_classes = len(classes) if classes else 0
    num_cols, cat_cols = info["numeric"], info["categorical"]
    if not num_cols and not cat_cols:
        return {"error": "no usable feature columns left", "dropped_columns": info["dropped_columns"]}
    Xd, yd = X.iloc[dev], y[dev]
    scoring, primary = scoring_for(task, n_classes)
    if task == "regression":
        folds = max(2, int(cfg.get("folds", 5)))
        cv = KFold(folds, shuffle=True, random_state=seed)
    else:
        smallest = int(pd.Series(yd).value_counts().min())
        folds = max(2, min(int(cfg.get("folds", 5)), smallest))
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed) if smallest >= 2 else KFold(folds, shuffle=True, random_state=seed)

    models = (model_factory or make_models)(task, num_cols, cat_cols, seed)
    results = {}
    for name, model in models.items():
        t0 = time.time()
        Xm = Xd if not name.startswith("dummy") else np.zeros((len(Xd), 1))
        res = cross_validate(model, Xm, yd, cv=cv, scoring=scoring, n_jobs=1)
        row = {}
        for k in scoring:
            v = res["test_" + k]
            if k in ("rmse", "mae"):
                v = -v
            row[k] = {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
        row["seconds"] = round(time.time() - t0, 2)
        results[name] = row

    real = {k: v for k, v in results.items() if not k.startswith("dummy")}
    best_name = max(real, key=lambda k: real[k][primary]["mean"])
    out = {
        "task": task, "classes": classes, "rows_total": int(len(raw)),
        "rows_dev": len(dev), "rows_holdout": len(hold),
        "rows_excluded_missing_target": len(splits.get("excluded_missing_target_idx", [])),
        "features_numeric": len(num_cols), "features_categorical": len(cat_cols),
        "coded_categorical": info["coded_categorical"], "numeric_as_text": info["numeric_as_text"],
        "dropped_columns": info["dropped_columns"], "dropped_by_user": info["dropped_by_user"],
        "cv_folds": folds, "primary_metric": primary, "models": results,
        "baseline": {"model": best_name, "metric": primary, "mean": real[best_name][primary]["mean"],
                     "std": real[best_name][primary]["std"]},
        "holdout": None,
    }
    if cfg.get("final"):
        best = models[best_name]
        best.fit(Xd, yd)                                              # fit on ALL dev rows, once
        hm = holdout_metrics(best, X.iloc[hold], y[hold], task, n_classes)
        out["holdout"] = {"model": best_name, "rows": len(hold), "metrics": hm,
                          "gap_vs_cv": round(hm[primary] - real[best_name][primary]["mean"], 4)}
    out["peak_memory_mb"] = peak_memory_mb()
    out["total_seconds"] = round(time.time() - t_all, 2)
    out["versions"] = {"python": sys.version.split()[0], "pandas": pd.__version__, "sklearn": sklearn.__version__,
                       "lightgbm": lightgbm.__version__}
    return out

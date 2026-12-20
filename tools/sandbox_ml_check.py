"""Run a REAL machine-learning job inside the sandbox and measure what it costs.

Why: the sandbox tests so far run tiny scripts. This answers "do real training runs fit inside the RAM cap and
the timeout?" before the agent starts writing such code in Weeks 2 to 4.

The script below is a plain, fixed template (it is NOT written by an LLM). It:
  1. reads the CSV from the read-only data folder,
  2. does simple cleaning (placeholder tokens -> missing, numbers stored as text -> numbers, drops ID-like,
     constant and very high-cardinality columns),
  3. cross-validates a dummy baseline, a linear model and LightGBM, with all fitted cleaning inside sklearn Pipelines,
  4. prints one `RESULT_JSON:` line and writes metrics.json to /output, with time and peak memory.

It is also the first draft of the Week 2 baseline script.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from sandbox.runner import DEFAULT_IMAGE, docker_available, image_exists, run_code

SCRIPT = r'''
import csv, json, os, re, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import sklearn, lightgbm
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier, LGBMRegressor

DATA_FILE = __DATA_FILE__
TARGET = __TARGET__
SEED = __SEED__
N_SPLITS = __N_SPLITS__
OUT_DIR = __OUT_DIR__
DROP = __DROP__
SYMBOLS = "[,\\s$" + chr(0x20B9) + chr(0x20AC) + chr(0xA3) + "%]"   # code points: works in Python re and Arrow regex
def peak_memory_mb():
    """Peak memory of this process in MB, or None where the `resource` module does not exist (Windows hosts).
    Inside the sandbox (Linux) it is always available."""
    try:
        import resource
    except ImportError:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)

TOKENS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?", "unknown", "missing", "#n/a", "nil"}
t_all = time.time()

with open(DATA_FILE, encoding="utf-8", errors="replace", newline="") as f:
    sample = f.read(50000)
try:
    delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
except csv.Error:
    delim = ","
raw = pd.read_csv(DATA_FILE, sep=delim, dtype=str, keep_default_na=False, encoding="utf-8", encoding_errors="replace")
dropped_by_user = [c for c in DROP if c in raw.columns and c != TARGET]
raw = raw.drop(columns=dropped_by_user)
if TARGET not in raw.columns:
    print("RESULT_JSON:" + json.dumps({"error": "target not found", "columns": list(raw.columns)}))
    sys.exit(2)

def clean_text(s):
    t = s.astype("string").str.strip()
    return t.mask(t.str.lower().isin(TOKENS))

df = pd.DataFrame({c: clean_text(raw[c]) for c in raw.columns})
df = df[df[TARGET].notna()].reset_index(drop=True)
y_raw = df[TARGET]
dropped = {}
num_cols, cat_cols = [], []
for c in df.columns:
    if c == TARGET:
        continue
    s = df[c]
    nn = s.dropna()
    if len(nn) == 0 or nn.nunique() <= 1:
        dropped[c] = "empty or constant"; continue
    plain = pd.to_numeric(nn, errors="coerce")
    cleaned = pd.to_numeric(nn.str.replace(SYMBOLS, "", regex=True), errors="coerce")
    if plain.notna().mean() >= 0.9:
        df[c] = pd.to_numeric(s, errors="coerce")
        nunique, whole = plain.nunique(), bool((plain.dropna() % 1 == 0).all())
        if nunique >= 0.95 * len(nn) and len(nn) > 20 and whole:
            dropped[c] = "ID-like"; continue
        num_cols.append(c)
    elif cleaned.notna().mean() >= 0.9:
        df[c] = pd.to_numeric(s.str.replace(SYMBOLS, "", regex=True), errors="coerce")
        num_cols.append(c)
    else:
        if nn.nunique() >= 0.95 * len(nn) and len(nn) > 20:
            dropped[c] = "ID-like"; continue
        if nn.nunique() > 50:
            dropped[c] = "too many distinct values (>50)"; continue
        cat_cols.append(c)

y_num = pd.to_numeric(y_raw, errors="coerce")
regression = bool(y_num.notna().mean() >= 0.9 and y_num.nunique() > 20)
if regression:
    keep = y_num.notna().to_numpy()
    y = y_num[keep].astype(float).to_numpy()
    classes = None
else:
    keep = np.ones(len(df), dtype=bool)
    le = LabelEncoder()
    y = le.fit_transform(y_raw.astype(str))
    classes = [str(c) for c in le.classes_]
X = df.loc[keep, num_cols + cat_cols].copy()
for c in cat_cols:
    X[c] = X[c].astype(object).where(X[c].notna(), np.nan)

def pre(scale):
    num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

if regression:
    cv = KFold(N_SPLITS, shuffle=True, random_state=SEED)
    scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}
    models = {
        "dummy_mean": DummyRegressor(),
        "ridge": Pipeline([("pre", pre(True)), ("m", Ridge(alpha=1.0))]),
        "lightgbm": Pipeline([("pre", pre(False)), ("m", LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=SEED, verbose=-1, n_jobs=2))]),
    }
else:
    cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    binary = len(classes) == 2
    scoring = ({"roc_auc": "roc_auc", "f1": "f1", "recall": "recall", "accuracy": "accuracy"} if binary
               else {"accuracy": "accuracy", "f1_macro": "f1_macro"})
    models = {
        "dummy_majority": DummyClassifier(strategy="most_frequent"),
        "logistic": Pipeline([("pre", pre(True)), ("m", LogisticRegression(max_iter=1000))]),
        "lightgbm": Pipeline([("pre", pre(False)), ("m", LGBMClassifier(n_estimators=200, learning_rate=0.05, random_state=SEED, verbose=-1, n_jobs=2))]),
    }

results = {}
for name, model in models.items():
    t0 = time.time()
    # The dummy models ignore features; give them a plain numeric matrix.
    Xm = X if not name.startswith("dummy") else np.zeros((len(X), 1))
    cvres = cross_validate(model, Xm, y, cv=cv, scoring=scoring, n_jobs=1)
    row = {}
    for k in scoring:
        v = cvres["test_" + k]
        if k in ("rmse", "mae"):
            v = -v
        row[k] = {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
    row["seconds"] = round(time.time() - t0, 2)
    results[name] = row

peak_mb = peak_memory_mb()
out = {
    "task": "regression" if regression else "classification",
    "classes": classes,
    "rows_used": int(len(y)), "features_numeric": len(num_cols), "features_categorical": len(cat_cols),
    "dropped_columns": dropped, "dropped_by_user": dropped_by_user, "cv_folds": N_SPLITS,
    "models": results, "peak_memory_mb": peak_mb, "total_seconds": round(time.time() - t_all, 2),
    "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__},
}
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
    json.dump(out, f, indent=2)
print("RESULT_JSON:" + json.dumps(out))
'''


def build_script(data_file: str, target: str, seed: int = 0, n_splits: int = 5, out_dir: str = "/output",
                 drop: list[str] | None = None) -> str:
    """Fill the template. `data_file` is the path as seen by the script (inside the container: /data/<name>)."""
    return (SCRIPT.replace("__DATA_FILE__", json.dumps(data_file))
            .replace("__TARGET__", json.dumps(target))
            .replace("__SEED__", str(int(seed)))
            .replace("__N_SPLITS__", str(int(n_splits)))
            .replace("__OUT_DIR__", json.dumps(out_dir))
            .replace("__DROP__", json.dumps(list(drop or []))))


def parse_result(stdout: str) -> dict | None:
    for line in reversed(stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    return None


def run_ml_check(
    csv_path: str | Path,
    target: str,
    output_dir: str | Path,
    memory: str = "2g",
    cpus: float = 2.0,
    timeout_s: int = 900,
    seed: int = 0,
    n_splits: int = 5,
    image: str = DEFAULT_IMAGE,
    drop: list[str] | None = None,
) -> dict:
    """Copy the CSV into a private folder, run the template in the sandbox, return what happened."""
    if not docker_available():
        return {"ok": False, "error": "Docker is not running. Start Docker Desktop and wait for 'Engine running'."}
    if not image_exists(image):
        return {"ok": False, "error": f"Image '{image}' not found. Build it: docker build -t {image} sandbox"}
    csv_path = Path(csv_path)
    with tempfile.TemporaryDirectory(prefix="autods_data_") as tmp:
        shutil.copy(csv_path, Path(tmp) / csv_path.name)       # mount only this one file's folder (least privilege)
        script = build_script(f"/data/{csv_path.name}", target, seed, n_splits, drop=drop)
        res = run_code(script, output_dir=Path(output_dir), data_dir=Path(tmp), timeout_s=timeout_s,
                       memory=memory, cpus=cpus, image=image)
    parsed = parse_result(res.stdout)
    return {
        "ok": res.ok and parsed is not None and "error" not in (parsed or {}),
        "returncode": res.returncode,
        "wall_seconds": round(res.duration_s, 1),
        "timed_out": res.timed_out,
        "killed_out_of_memory": res.killed,
        "memory_limit": memory,
        "result": parsed,
        "stderr_tail": res.stderr[-1500:],
    }


def suspicious_scores(result: dict, limit: float = 0.995) -> list[str]:
    """Near-perfect scores almost always mean a column gives the answer away (leakage)."""
    out = []
    for model, row in (result or {}).get("models", {}).items():
        if model.startswith("dummy"):
            continue
        for metric in ("roc_auc", "accuracy", "r2"):
            if metric in row and row[metric]["mean"] >= limit:
                out.append(f"{model} {metric}={row[metric]['mean']}")
    return out

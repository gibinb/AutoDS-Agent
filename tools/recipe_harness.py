"""Runs INSIDE the sandbox, pasted after tools/cross_validate.py (so it has no project imports).

A recipe is a small Python module written by the Coder:

    def transform(X):                 # required. X = feature table, every cell is TEXT, the target is not there
        ...                           # clean and add columns, ROW BY ROW only
        return X
    def make_model(name, seed):       # optional. Return an unfitted estimator, or None for the default
        return None

The harness owns the data loading, the folds, the preprocessing pipeline and the scores.
"""


def check_transform(transform, X_raw):
    """Apply the recipe and refuse anything that is not row by row."""
    out = transform(X_raw.copy())
    if not isinstance(out, pd.DataFrame):
        raise ValueError("transform must return a pandas DataFrame")
    if len(out) != len(X_raw) or not out.index.equals(X_raw.index):
        raise ValueError("transform must keep every row, in the same order")
    if not out.columns.is_unique or not 1 <= out.shape[1] <= 200:
        raise ValueError("transform must return 1 to 200 columns with unique names")
    # A row-by-row recipe gives the same values on half of the table. A median or a category code learned from
    # many rows usually does not.
    half = len(X_raw) // 2
    parts = pd.concat([transform(X_raw.iloc[:half].copy()), transform(X_raw.iloc[half:].copy())])
    for col in out.columns:
        a, b = out[col], parts[col] if col in parts else None
        if b is None:
            raise ValueError(f"column '{col}' depends on which rows are present")
        na, nb = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
        same_number = np.isclose(na.to_numpy(dtype=float), nb.to_numpy(dtype=float))
        same_text = (a.astype(str) == b.astype(str)).to_numpy()
        both_missing = (a.isna() & b.isna()).to_numpy()
        if not (same_number | same_text | both_missing).all():
            raise ValueError(f"column '{col}' is not computed row by row (it changes when only half the rows are given). "
                             "Do not use median, mean, ranks or category codes; missing values are imputed later")
    return out


def run_recipe(cfg):
    raw = pd.read_csv(cfg["data_csv"], dtype=str, keep_default_na=False, encoding="utf-8")
    target, task = cfg["target"], cfg["task"]
    recipe = {"pd": pd, "np": np}
    exec(compile(cfg["recipe"], "recipe.py", "exec"), recipe)
    if not callable(recipe.get("transform")):
        raise ValueError("the recipe must define transform(X)")
    out = check_transform(recipe["transform"], raw.drop(columns=[target]))
    if target in out.columns:
        raise ValueError("transform must not create a column with the target's name")
    text = out.astype(object).where(out.notna(), "").astype(str)
    text = text.drop(columns=[c for c in cfg.get("drop", []) if c in text.columns])
    text[target] = raw[target]
    table = cfg["data_csv"] + ".recipe.csv" if cfg.get("tmp_csv") is None else cfg["tmp_csv"]
    text.to_csv(table, index=False, encoding="utf-8")

    def factory(task, num_cols, cat_cols, seed):
        defaults = make_models(task, num_cols, cat_cols, seed)
        dummy = next(k for k in defaults if k.startswith("dummy"))
        models = {dummy: defaults[dummy]}
        for name in cfg["models"]:
            est = recipe["make_model"](name, seed) if callable(recipe.get("make_model")) else None
            if est is None and name in defaults:
                models[name] = defaults[name]
                continue
            if est is None:
                est = builtin(name, task, seed)
            if task == "classification" and "class_weight" in est.get_params():
                est.set_params(class_weight="balanced")
            models[name] = Pipeline([("pre", _preprocessor(num_cols, cat_cols, name in ("logistic", "ridge"))), ("m", est)])
        return models

    res = run_job(dict(cfg, data_csv=table, drop=()), model_factory=factory)
    res["recipe_columns"] = [c for c in text.columns if c != target]
    return res


def builtin(name, task, seed):
    reg = task == "regression"
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        cls = RandomForestRegressor if reg else RandomForestClassifier
        return cls(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=2)
    if name == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor
        cls = XGBRegressor if reg else XGBClassifier
        return cls(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=seed, n_jobs=2)
    raise ValueError(f"unknown model '{name}'")

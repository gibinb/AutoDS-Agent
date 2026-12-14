"""Find relationships BETWEEN columns. No LLM inside.

The profiler describes one column at a time, so it cannot see that `alive` is a copy of the target
`survived`. This module looks at pairs of columns and reports:

  exact_copies      two columns hold identical values
  one_to_one        every value of A maps to exactly one value of B and back (a recoding, e.g. 1/2/3 <-> First/Second/Third)
  near_functional   A (almost) determines B, but not the other way round (B is derived from A, e.g. who -> adult_male)
  target_leaks      a feature that copies, recodes or (almost) determines the target
  high_correlation  two numeric features with |r| >= 0.999 (redundant)

These are HINTS for the Planner and the user. The real leakage guard in Week 5 decides what to do.
Only low-cardinality columns are compared: a column with many distinct values can "determine" anything by
chance (an ID determines everything), so columns need at least `min_group` rows per distinct value on average.
"""
from __future__ import annotations

import pandas as pd

from tools.profile_dataset import PLACEHOLDERS


def _clean(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.strip()
    return t.mask(t.str.lower().isin(PLACEHOLDERS)).fillna("<NA>")


def _numeric_view(clean_col: pd.Series):
    """(numbers, share of NON-BLANK cells that are numeric, count of non-blank cells).
    A column that is half empty can still be a perfectly good numeric column."""
    nonblank = clean_col != "<NA>"
    n_nb = int(nonblank.sum())
    x = pd.to_numeric(clean_col.mask(~nonblank), errors="coerce")
    return x, (float(x.notna().sum() / n_nb) if n_nb else 0.0), n_nb


def _purity(ca, cb) -> tuple[float, float]:
    """(how well a determines b, how well b determines a). 1.0 means perfectly."""
    g = pd.DataFrame({"a": ca, "b": cb}).groupby(["a", "b"]).size()
    n = g.sum()
    return float(g.groupby(level=0).max().sum() / n), float(g.groupby(level=1).max().sum() / n)


def find_relations(
    df: pd.DataFrame,
    target: str | None = None,
    max_unique: int = 50,
    min_group: int = 5,
    purity: float = 0.995,
    leak_purity: float = 0.98,
    corr: float = 0.999,
    max_rows: int = 100_000,
    top: int = 15,
    seed: int = 0,
) -> dict:
    d = df.sample(max_rows, random_state=seed) if len(df) > max_rows else df
    n = len(d)
    out: dict = {
        "rows_used": int(n),
        "exact_copies": [],
        "one_to_one": [],
        "near_functional": [],
        "target_leaks": [],
        "high_correlation": [],
    }
    if n < 2 * min_group or d.shape[1] > 200:
        out["note"] = "skipped (too few rows or too many columns)"
        return out

    clean = {c: _clean(d[c]) for c in d.columns}
    codes, nun = {}, {}
    for c, t in clean.items():
        cd, uniques = pd.factorize(t)
        codes[c], nun[c] = cd, len(uniques)
    limit = min(max_unique, n // min_group)
    cand = [c for c in d.columns if 2 <= nun[c] <= limit]
    feats = [c for c in cand if c != target]

    # ---- pairs of features ----
    near = []
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            p_ab, p_ba = _purity(codes[a], codes[b])
            if p_ab >= purity and p_ba >= purity:
                if bool((clean[a] == clean[b]).all()):
                    out["exact_copies"].append([a, b])
                else:
                    out["one_to_one"].append([a, b])
            elif p_ab >= purity:
                near.append({"determinant": a, "determined": b, "purity": round(p_ab, 4)})
            elif p_ba >= purity:
                near.append({"determinant": b, "determined": a, "purity": round(p_ba, 4)})
    near.sort(key=lambda r: (-r["purity"], r["determinant"], r["determined"]))
    out["near_functional"] = near[:top]
    out["near_functional_total"] = len(near)

    # ---- features that give away the target ----
    if target is not None and target in d.columns:
        t_clean, t_codes, t_nun = clean[target], codes[target], nun[target]
        t_x, t_share, t_nb = _numeric_view(t_clean)
        if 2 <= t_nun <= 20:  # classification
            baseline = float(pd.Series(t_codes).value_counts(normalize=True).iloc[0])
            if baseline < leak_purity:
                for c in feats:
                    p_ct, p_tc = _purity(codes[c], t_codes)
                    if p_ct >= leak_purity:
                        if bool((clean[c] == t_clean).all()):
                            kind = "is an exact copy of"
                        elif p_tc >= purity:
                            kind = "is a one-to-one recoding of"
                        else:
                            kind = "almost determines"
                        out["target_leaks"].append({"column": c, "kind": kind, "purity": round(p_ct, 4)})
        elif t_nb >= 30 and t_share >= 0.9 and t_x.nunique() > 20:  # regression (the target may have blanks)
            for c in d.columns:
                if c == target:
                    continue
                x, share, n_nb = _numeric_view(clean[c])
                both = x.notna() & t_x.notna()
                if n_nb >= 30 and share >= 0.9 and x.nunique() > 2 and int(both.sum()) >= 30:
                    r = x[both].corr(t_x[both])
                    if pd.notna(r) and abs(r) >= corr:
                        out["target_leaks"].append({"column": c, "kind": "is numerically almost identical to", "purity": round(float(abs(r)), 5)})

    # ---- redundant numeric features ----
    numeric = {}
    for c in d.columns:
        if c == target:
            continue
        x, share, n_nb = _numeric_view(clean[c])
        if n_nb >= 30 and share >= 0.9 and x.nunique() > 10:
            numeric[c] = x
    if 2 <= len(numeric) <= 60:
        cm = pd.DataFrame(numeric).corr()
        cols = list(cm.columns)
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                r = cm.loc[a, b]
                if pd.notna(r) and abs(r) >= corr:
                    out["high_correlation"].append([a, b, round(float(r), 5)])
    out["high_correlation"] = out["high_correlation"][:top]
    return out


def relation_warnings(rel: dict, target: str | None, limit: int = 10) -> list[str]:
    w: list[str] = []
    for r in rel.get("target_leaks", []):
        w.append(f"possible LEAK: '{r['column']}' {r['kind']} the target '{target}' (match {r['purity']})")
    for a, b in rel.get("exact_copies", []):
        w.append(f"'{a}' and '{b}' are identical columns; keep only one")
    for a, b in rel.get("one_to_one", []):
        w.append(f"'{a}' and '{b}' carry the same information (one-to-one recoding); keep only one")
    for a, b, r in rel.get("high_correlation", []):
        w.append(f"'{a}' and '{b}' are almost perfectly correlated (r={r}); keep only one")
    total = rel.get("near_functional_total", 0)
    if total:
        w.append(f"{total} column pair{'s' if total != 1 else ''} where one column is derived from another (see relations.near_functional)")
    return w[:limit]

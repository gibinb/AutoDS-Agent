import numpy as np
import pandas as pd
import pytest

from tools.make_split import (HoldoutAlreadyUsed, assert_holdout_unused, load_split, make_split, mark_holdout_used,
                              save_split)


def labels(n=1000, p=0.2, seed=0):
    rng = np.random.default_rng(seed)
    return np.where(rng.random(n) < p, "Yes", "No")


def test_split_covers_every_row_once_and_has_no_overlap():
    y = labels()
    s = make_split(y, "classification", seed=1)
    dev, hold, excl = set(s["dev_idx"]), set(s["holdout_idx"]), set(s["excluded_missing_target_idx"])
    assert dev.isdisjoint(hold) and not excl
    assert dev | hold == set(range(len(y)))
    assert 0.18 <= len(hold) / len(y) <= 0.22


def test_classification_split_is_stratified():
    y = labels(2000, p=0.1)
    s = make_split(y, "classification", seed=2)
    share_dev = s["class_counts"]["dev"]["Yes"] / len(s["dev_idx"])
    share_hold = s["class_counts"]["holdout"]["Yes"] / len(s["holdout_idx"])
    assert abs(share_dev - share_hold) < 0.01


def test_tiny_classes_are_kept_in_both_parts_when_possible():
    y = ["a"] * 200 + ["b"] * 3 + ["c"]                  # class c has a single row
    s = make_split(y, "classification", seed=0)
    cc = s["class_counts"]
    assert cc["holdout"]["b"] >= 1 and cc["dev"]["b"] >= 1
    assert "c" in cc["dev"] and "c" not in cc["holdout"]


def test_same_seed_same_split_different_seed_different_split():
    y = labels()
    a, b, c = make_split(y, "classification", seed=3), make_split(y, "classification", seed=3), make_split(y, "classification", seed=4)
    assert a == b and a["holdout_idx"] != c["holdout_idx"]


def test_missing_targets_are_excluded_from_both_parts():
    y = pd.Series(labels(300)).astype(object)
    y.iloc[[0, 5, 9]] = ""
    y.iloc[[2]] = "N/A"
    s = make_split(y, "classification", seed=0)
    assert s["excluded_missing_target_idx"] == [0, 2, 5, 9]
    assert not ({0, 2, 5, 9} & (set(s["dev_idx"]) | set(s["holdout_idx"])))


def test_regression_split_keeps_the_distribution():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.lognormal(3, 1, 3000))                      # heavily skewed target
    s = make_split(y.astype(str), "regression", seed=1)
    dev, hold = y.iloc[s["dev_idx"]], y.iloc[s["holdout_idx"]]
    assert abs(dev.median() - hold.median()) / y.median() < 0.08
    assert abs(dev.quantile(0.9) - hold.quantile(0.9)) / y.quantile(0.9) < 0.15


def test_group_aware_split_never_separates_a_group():
    rng = np.random.default_rng(1)
    groups = rng.integers(0, 120, 1500)                           # about 12 rows per customer
    s = make_split(labels(1500), "classification", seed=2, groups=groups)
    dev_g, hold_g = set(groups[s["dev_idx"]]), set(groups[s["holdout_idx"]])
    assert dev_g.isdisjoint(hold_g) and s["grouped"]
    assert 0.15 <= len(s["holdout_idx"]) / 1500 <= 0.30


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        make_split(labels(), "clustering")
    with pytest.raises(ValueError):
        make_split(labels(), "classification", holdout_frac=0.7)
    with pytest.raises(ValueError):
        make_split(["a", "b", "a"], "classification")


def test_holdout_can_be_used_only_once(tmp_path):
    path = save_split(tmp_path / "s" / "splits.json", make_split(labels(), "classification"), extra={"input_sha256": "abc"})
    assert load_split(path)["input_sha256"] == "abc" and not load_split(path)["holdout_used"]
    assert_holdout_unused(path)                                    # fine before use
    mark_holdout_used(path)
    assert load_split(path)["holdout_used"] and load_split(path)["holdout_used_at"]
    with pytest.raises(HoldoutAlreadyUsed):
        mark_holdout_used(path)
    with pytest.raises(HoldoutAlreadyUsed):
        assert_holdout_unused(path)

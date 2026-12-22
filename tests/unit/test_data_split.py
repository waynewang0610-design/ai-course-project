"""数据加载与 train/val/test 三划分的单元测试。"""

import numpy as np
import pytest

from ai_project.data import load_dataset, stratified_train_val_test_split


def test_load_dataset_returns_expected_shape_for_breast_cancer() -> None:
    ds = load_dataset("breast_cancer")
    assert ds.X.shape == (569, 30)
    assert ds.is_binary
    assert ds.class_names == ["malignant", "benign"]


def test_load_dataset_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="未知数据集"):
        load_dataset("iris")


def test_three_way_split_is_disjoint_and_covers_all_samples() -> None:
    ds = load_dataset("breast_cancer")
    sp = stratified_train_val_test_split(ds.y, seed=42, test_size=0.2, val_size=0.2)
    train, val, test = set(sp.train), set(sp.val), set(sp.test)
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert train | val | test == set(range(len(ds.y)))
    assert abs(len(sp.test) / len(ds.y) - 0.2) < 0.01
    assert abs(len(sp.val) / len(ds.y) - 0.2) < 0.01


def test_three_way_split_is_reproducible_for_same_seed() -> None:
    ds = load_dataset("breast_cancer")
    a = stratified_train_val_test_split(ds.y, seed=1)
    b = stratified_train_val_test_split(ds.y, seed=1)
    assert np.array_equal(a.train, b.train)
    assert np.array_equal(a.val, b.val)
    assert np.array_equal(a.test, b.test)


def test_three_way_split_keeps_class_ratio_in_each_part() -> None:
    ds = load_dataset("breast_cancer")
    sp = stratified_train_val_test_split(ds.y, seed=0)
    overall = (ds.y == 0).mean()
    for part in (sp.train, sp.val, sp.test):
        assert abs((ds.y[part] == 0).mean() - overall) < 0.03

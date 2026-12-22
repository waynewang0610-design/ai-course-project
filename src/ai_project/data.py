"""数据加载与分层 train/val/test 三划分。

- 数据均来自 scikit-learn 内置数据集（无需联网、无需登录，不随仓库提交数据文件）：
  * breast_cancer: Breast Cancer Wisconsin (Diagnostic)，569 样本、30 个数值特征，二分类
    （malignant 恶性 = 0，benign 良性 = 1）。原始来源：UCI Machine Learning Repository。
  * wine: Wine recognition，178 样本、13 个数值特征，三分类。原始来源：UCI。
- 每个种子做一次分层三划分，并保留原始样本编号，便于失败案例分析。

三个子集的职责（课程工程规范 5.1）：
    train  拟合模型参数与 StandardScaler
    val    参数实验：扫描并选择超参数
    test   方案冻结后的最终无偏评估（主对比、终评）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Dataset:
    """表格分类数据集。

    Attributes:
        X: 形状 ``(n_samples, n_features)`` 的 float 特征矩阵，无缺失值。
        y: 形状 ``(n_samples,)`` 的 int 标签，取值为 ``0..n_classes-1``。
    """

    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    class_names: list[str]
    source: str

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def is_binary(self) -> bool:
        return self.n_classes == 2


@dataclass(frozen=True)
class SplitIndices:
    """一次三划分的样本编号（均为原始数据集中的行号，已排序）。"""

    seed: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def load_dataset(name: str) -> Dataset:
    """加载内置数据集。

    Args:
        name: ``"breast_cancer"`` 或 ``"wine"``。

    Raises:
        ValueError: 数据集名称不支持。
    """
    key = name.lower()
    if key in {"breast_cancer", "breast"}:
        d = load_breast_cancer()
        return Dataset(
            name="breast_cancer",
            X=d.data.astype(float),
            y=d.target.astype(int),
            feature_names=list(d.feature_names),
            class_names=[str(c) for c in d.target_names],
            source="sklearn.datasets.load_breast_cancer "
            "(UCI Breast Cancer Wisconsin Diagnostic)",
        )
    if key == "wine":
        d = load_wine()
        return Dataset(
            name="wine",
            X=d.data.astype(float),
            y=d.target.astype(int),
            feature_names=list(d.feature_names),
            class_names=[str(c) for c in d.target_names],
            source="sklearn.datasets.load_wine (UCI Wine)",
        )
    raise ValueError(f"未知数据集: {name}，可选 breast_cancer 或 wine")


def stratified_train_val_test_split(
    y: np.ndarray, seed: int, test_size: float = 0.2, val_size: float = 0.2
) -> SplitIndices:
    """按类别分层，把样本划分为 train / val / test 三部分。

    Args:
        y: 标签数组，形状 ``(n_samples,)``。
        seed: 随机种子，同一种子结果固定。
        test_size: 测试集占全体样本的比例。
        val_size: 验证集占全体样本的比例。

    Returns:
        :class:`SplitIndices`，三部分两两不相交且并集为全体样本。
    """
    idx = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=y
    )
    val_fraction_of_rest = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_fraction_of_rest,
        random_state=seed,
        stratify=y[train_val_idx],
    )
    return SplitIndices(
        seed=seed,
        train=np.sort(train_idx),
        val=np.sort(val_idx),
        test=np.sort(test_idx),
    )


def split_table(y: np.ndarray, splits: list[SplitIndices]) -> list[dict]:
    """生成逐样本的划分归属表（seed, sample_index, split, label），便于追溯划分。"""
    rows = []
    for sp in splits:
        for name, indices in (("train", sp.train), ("val", sp.val), ("test", sp.test)):
            for i in indices:
                rows.append(
                    {
                        "seed": sp.seed,
                        "sample_index": int(i),
                        "split": name,
                        "label": int(y[i]),
                    }
                )
    return rows

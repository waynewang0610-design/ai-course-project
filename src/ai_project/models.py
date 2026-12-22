"""三种分类方法：决策树（基线）、KNN、SVM(RBF)。"""

from __future__ import annotations

from typing import Any

from sklearn.base import ClassifierMixin
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .utils import MODEL_ORDER

_PARAM_KEYS = [
    "criterion",
    "max_depth",
    "n_neighbors",
    "weights",
    "kernel",
    "C",
    "gamma",
]


def build_model(
    name: str,
    model_params: dict[str, dict[str, Any]],
    seed: int,
    **overrides: Any,
) -> ClassifierMixin:
    """按配置构造模型。

    Args:
        name: ``"DecisionTree"`` / ``"KNN"`` / ``"SVM-RBF"``。
        model_params: 配置中的默认超参数，按模型名索引。
        seed: 随机种子（决策树与 SVM 使用）。
        **overrides: 参数实验中临时替换的超参数，例如 ``max_depth=3``。

    Raises:
        ValueError: 模型名未知。
    """
    params = dict(model_params.get(name, {}))
    params.update(overrides)
    if name == "DecisionTree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if name == "KNN":
        return KNeighborsClassifier(**params)
    if name == "SVM-RBF":
        return SVC(random_state=seed, **params)
    raise ValueError(f"未知模型: {name}，可选 {MODEL_ORDER}")


def model_params_str(model: ClassifierMixin) -> str:
    """把模型的关键超参数写成 ``k=v; k=v`` 形式，写入结果表。"""
    params = model.get_params()
    return "; ".join(f"{k}={params[k]}" for k in _PARAM_KEYS if k in params)

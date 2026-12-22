"""读取并校验实验配置（单一配置源：``configs/default.yaml``）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .utils import find_project_root

DEFAULT_CONFIG_REL = Path("configs") / "default.yaml"
SUPPORTED_DATASETS = ("breast_cancer", "wine")


@dataclass(frozen=True)
class SplitConfig:
    """train/val/test 划分比例（占全体样本的比例）。"""

    test_size: float = 0.2
    val_size: float = 0.2

    def __post_init__(self) -> None:
        if not (0 < self.test_size < 1 and 0 < self.val_size < 1):
            raise ValueError("split.test_size 与 split.val_size 必须在 (0, 1) 内")
        if self.test_size + self.val_size >= 1:
            raise ValueError("split.test_size + split.val_size 必须小于 1")


@dataclass(frozen=True)
class ParamScan:
    """一个模型的参数扫描：参数名与候选值列表。"""

    model: str
    param: str
    values: list[Any]


@dataclass(frozen=True)
class ExperimentConfig:
    """完整实验配置。"""

    dataset: str = "breast_cancer"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 42])
    split: SplitConfig = field(default_factory=SplitConfig)
    model_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    selection_metric: str = "f1_macro"
    timing_repeats: int = 7
    param_scans: list[ParamScan] = field(default_factory=list)
    config_path: Path | None = None


_SCAN_KEYS = {
    "decision_tree_max_depth": ("DecisionTree", "max_depth"),
    "knn_n_neighbors": ("KNN", "n_neighbors"),
    "svm_C": ("SVM-RBF", "C"),
}


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    """读取 YAML 配置并转换为 :class:`ExperimentConfig`。

    Args:
        path: 配置文件路径；默认使用仓库根目录下的 ``configs/default.yaml``。

    Returns:
        校验后的实验配置。

    Raises:
        FileNotFoundError: 配置文件不存在。
        ValueError: 数据集名称不支持、种子列表为空或划分比例非法。
    """
    cfg_path = Path(path) if path else find_project_root() / DEFAULT_CONFIG_REL
    if not cfg_path.is_file():
        raise FileNotFoundError(f"找不到配置文件: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    dataset = str(raw.get("dataset", "breast_cancer"))
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"未知数据集 {dataset!r}，可选 {SUPPORTED_DATASETS}")
    seeds = [int(s) for s in raw.get("seeds", [0, 1, 42])]
    if not seeds:
        raise ValueError("seeds 不能为空")

    split_raw = raw.get("split", {}) or {}
    split = SplitConfig(
        test_size=float(split_raw.get("test_size", 0.2)),
        val_size=float(split_raw.get("val_size", 0.2)),
    )

    model_params = {
        "DecisionTree": dict(raw.get("decision_tree", {}) or {}),
        "KNN": dict(raw.get("knn", {}) or {}),
        "SVM-RBF": dict(raw.get("svm", {}) or {}),
    }

    scans: list[ParamScan] = []
    pe = raw.get("param_experiment", {}) or {}
    for key, (model, param) in _SCAN_KEYS.items():
        if key in pe:
            scans.append(ParamScan(model=model, param=param, values=list(pe[key])))

    return ExperimentConfig(
        dataset=dataset,
        seeds=seeds,
        split=split,
        model_params=model_params,
        selection_metric=str(pe.get("selection_metric", "f1_macro")),
        timing_repeats=int(raw.get("timing_repeats", 7)),
        param_scans=scans,
        config_path=cfg_path,
    )

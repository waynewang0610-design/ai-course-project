"""配置读取与校验的单元测试。"""

from pathlib import Path

import pytest

from ai_project.config import SplitConfig, load_config


def test_default_config_loads_three_seeds_and_three_way_split() -> None:
    cfg = load_config()
    assert len(cfg.seeds) >= 3
    assert cfg.split.test_size + cfg.split.val_size < 1
    assert {s.model for s in cfg.param_scans} == {"DecisionTree", "KNN", "SVM-RBF"}


def test_split_config_rejects_overlapping_proportions() -> None:
    with pytest.raises(ValueError, match="小于 1"):
        SplitConfig(test_size=0.6, val_size=0.5)


def test_load_config_raises_for_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="找不到配置文件"):
        load_config(tmp_path / "nope.yaml")

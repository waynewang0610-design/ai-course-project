"""验证集选参规则的单元测试。"""

import pandas as pd

from ai_project.config import ParamScan
from ai_project.experiments import select_best_params


def _val_summary() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": ["KNN"] * 3 + ["SVM-RBF"] * 2,
            "param_value": ["1", "3", "5", "1", "10"],
            "f1_macro_mean": [0.90, 0.95, 0.95, 0.80, 0.97],
            "accuracy_mean": [0.91, 0.94, 0.96, 0.82, 0.98],
        }
    )


def test_selection_picks_highest_validation_metric() -> None:
    scans = [ParamScan("SVM-RBF", "C", [1, 10])]
    sel = select_best_params(_val_summary(), scans, "f1_macro")
    assert sel.loc[0, "selected_value"] == "10"


def test_selection_breaks_ties_by_validation_accuracy() -> None:
    scans = [ParamScan("KNN", "n_neighbors", [1, 3, 5])]
    sel = select_best_params(_val_summary(), scans, "f1_macro")
    # K=3 与 K=5 的验证集 Macro-F1 相同，K=5 的验证集 Accuracy 更高
    assert sel.loc[0, "selected_value"] == "5"

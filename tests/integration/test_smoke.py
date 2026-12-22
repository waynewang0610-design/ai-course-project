"""端到端冒烟测试：主对比与参数实验能跑通并写出结果文件。"""

from pathlib import Path

import pandas as pd

from ai_project.cli import main


def test_main_command_writes_test_results(tmp_path: Path) -> None:
    assert main(["main", "--seeds", "0", "--output-root", str(tmp_path)]) == 0
    runs = pd.read_csv(tmp_path / "results" / "raw" / "main_runs_breast_cancer.csv")
    assert set(runs["eval_split"]) == {"test"}
    assert set(runs["model"]) == {"DecisionTree", "KNN", "SVM-RBF"}
    assert (tmp_path / "figures" / "main_comparison_breast_cancer.png").is_file()


def test_param_command_scans_on_validation_and_reports_on_test(
    tmp_path: Path,
) -> None:
    assert main(["param", "--seeds", "0", "--output-root", str(tmp_path)]) == 0
    val_runs = pd.read_csv(
        tmp_path / "results" / "raw" / "param_val_runs_breast_cancer.csv"
    )
    final_runs = pd.read_csv(
        tmp_path / "results" / "raw" / "final_test_runs_breast_cancer.csv"
    )
    assert set(val_runs["eval_split"]) == {"val"}
    assert set(val_runs["fit_split"]) == {"train"}
    assert set(final_runs["eval_split"]) == {"test"}
    assert set(final_runs["variant"]) == {"default", "val_selected"}
    selected = pd.read_csv(
        tmp_path / "results" / "summary" / "selected_params_breast_cancer.csv"
    )
    assert selected["selection_metric"].str.startswith("val_").all()

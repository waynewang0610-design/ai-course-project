"""指标计算的单元测试（小样例可人工核对）。"""

import numpy as np
import pytest

from ai_project.evaluate import compute_metrics


def test_metrics_match_hand_computed_values_for_binary_case() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    m = compute_metrics(y_true, y_pred, is_binary=True)
    assert m["accuracy"] == pytest.approx(0.75)
    # 恶性(0)为正类：precision=1/1，recall=1/2 -> F1=2/3
    assert m["f1_binary_malignant"] == pytest.approx(2 / 3)
    # 良性(1)：precision=2/3，recall=1 -> F1=0.8；macro=(2/3+0.8)/2
    assert m["f1_macro"] == pytest.approx((2 / 3 + 0.8) / 2)


def test_metrics_return_nan_binary_f1_for_multiclass() -> None:
    y = np.array([0, 1, 2])
    m = compute_metrics(y, y, is_binary=False)
    assert np.isnan(m["f1_binary_malignant"])
    assert m["accuracy"] == pytest.approx(1.0)

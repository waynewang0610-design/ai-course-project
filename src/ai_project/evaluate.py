"""训练与评估：统一的标准化、计时与指标计算。

公平协议：
- 三种方法共用同一个种子下的 train/val/test 划分；
- ``StandardScaler`` 只在“用于拟合模型的那部分数据”上 fit（训练模型时为 train，
  终评时在 train+val 上重新拟合），绝不使用评估子集的统计量；
- 模型随机种子 = 划分种子。
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from .data import Dataset, SplitIndices
from .models import build_model, model_params_str
from .utils import MODEL_ORDER

METRIC_COLS = [
    "accuracy",
    "f1_macro",
    "f1_binary_malignant",
    "train_time_ms",
    "predict_time_ms",
]


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, is_binary: bool
) -> dict[str, float]:
    """计算 Accuracy、Macro-F1，以及二分类时以恶性(0)为正类的 F1。

    Args:
        y_true: 真实标签，形状 ``(n_samples,)``。
        y_pred: 预测标签，形状同上。
        is_binary: 是否二分类；为 False 时 ``f1_binary_malignant`` 记为 NaN。
    """
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }
    if is_binary:
        # 恶性(malignant)=0 作为正类：漏诊恶性更严重，因此关注恶性类的 F1
        out["f1_binary_malignant"] = float(f1_score(y_true, y_pred, pos_label=0))
    else:
        out["f1_binary_malignant"] = float("nan")
    return out


def fit_and_score(
    ds: Dataset,
    model_name: str,
    model_params: dict[str, dict[str, Any]],
    seed: int,
    fit_idx: np.ndarray,
    eval_idx: np.ndarray,
    fit_split: str,
    eval_split: str,
    experiment: str,
    timing_repeats: int = 7,
    **overrides: Any,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """在 ``fit_idx`` 上训练模型，在 ``eval_idx`` 上评估。

    Args:
        ds: 数据集。
        model_name: 模型名。
        model_params: 默认超参数。
        seed: 随机种子。
        fit_idx: 用于拟合 scaler 与模型的样本编号。
        eval_idx: 用于评估的样本编号（与 fit_idx 不相交）。
        fit_split: 拟合子集名称（``"train"`` 或 ``"train+val"``）。
        eval_split: 评估子集名称（``"val"`` 或 ``"test"``）。
        experiment: 实验名（``"main"`` / ``"param_val"`` / ``"final_test"``）。
        timing_repeats: 计时重复次数，取中位数。
        **overrides: 覆盖的超参数。

    Returns:
        (指标行, 评估子集逐样本预测表)。
    """
    scaler = StandardScaler().fit(ds.X[fit_idx])
    X_fit = scaler.transform(ds.X[fit_idx])
    y_fit = ds.y[fit_idx]
    X_eval = scaler.transform(ds.X[eval_idx])
    y_eval = ds.y[eval_idx]

    # 计时：预热一次后重复多次取中位数，降低偶发抖动
    model = build_model(model_name, model_params, seed, **overrides)
    model.fit(X_fit, y_fit)
    fit_times = []
    for _ in range(max(1, timing_repeats)):
        model = build_model(model_name, model_params, seed, **overrides)
        t0 = time.perf_counter()
        model.fit(X_fit, y_fit)
        fit_times.append(time.perf_counter() - t0)

    y_pred = model.predict(X_eval)
    pred_times = []
    for _ in range(max(1, timing_repeats)):
        t0 = time.perf_counter()
        y_pred = model.predict(X_eval)
        pred_times.append(time.perf_counter() - t0)

    row: dict[str, Any] = {
        "dataset": ds.name,
        "experiment": experiment,
        "model": model_name,
        "seed": seed,
        "fit_split": fit_split,
        "eval_split": eval_split,
        "n_fit": len(fit_idx),
        "n_eval": len(eval_idx),
        "params": model_params_str(model),
    }
    row.update(compute_metrics(y_eval, y_pred, ds.is_binary))
    row["train_time_ms"] = float(np.median(fit_times)) * 1e3
    row["predict_time_ms"] = float(np.median(pred_times)) * 1e3
    row["n_errors"] = int((y_pred != y_eval).sum())

    preds = pd.DataFrame(
        {
            "dataset": ds.name,
            "experiment": experiment,
            "model": model_name,
            "seed": seed,
            "eval_split": eval_split,
            "sample_index": eval_idx,
            "y_true": y_eval,
            "y_pred": y_pred,
            "true_class": [ds.class_names[i] for i in y_eval],
            "pred_class": [ds.class_names[i] for i in y_pred],
            "correct": y_pred == y_eval,
        }
    )
    return row, preds


def train_val_union(split: SplitIndices) -> np.ndarray:
    """返回 train 与 val 的并集（用于终评时重新训练）。"""
    return np.sort(np.concatenate([split.train, split.val]))


def summarize(
    runs: pd.DataFrame, group_cols: tuple[str, ...] = ("dataset", "model")
) -> pd.DataFrame:
    """按组汇总均值、标准差与种子数（样本标准差，ddof=1）。"""
    group_cols = list(group_cols)
    agg: dict[str, tuple] = {}
    for c in METRIC_COLS:
        if c in runs.columns:
            agg[f"{c}_mean"] = (c, "mean")
            agg[f"{c}_std"] = (c, "std")
    agg["n_seeds"] = ("seed", "nunique")
    agg["seeds"] = ("seed", lambda s: ",".join(str(x) for x in sorted(set(s))))
    out = runs.groupby(group_cols, sort=False).agg(**agg).reset_index()
    if "model" in out.columns:
        order = {m: i for i, m in enumerate(MODEL_ORDER)}
        out["_order"] = out["model"].map(order)
        sort_cols = [c for c in group_cols if c != "model"] + ["_order"]
        out = out.sort_values(sort_cols, kind="stable").drop(columns="_order")
    return out.reset_index(drop=True)


def build_error_tables(
    ds: Dataset, preds: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """整理测试集上的易错样本。

    Returns:
        errors_long: 每一个分错的 (模型, 种子, 样本)。
        error_summary: 每个样本被各方法分错的次数（按模型统计 + 合计），
            并附带前 6 个原始特征值，便于失败分析。
    """
    errors_long = preds[~preds["correct"]].drop(columns=["correct"])
    errors_long = errors_long.reset_index(drop=True)

    n_seeds = preds["seed"].nunique()
    first_model = MODEL_ORDER[0]
    test_counts = preds[preds["model"] == first_model].groupby("sample_index").size()
    per_model = (
        errors_long.groupby(["sample_index", "model"]).size().unstack(fill_value=0)
    )
    for m in MODEL_ORDER:
        if m not in per_model.columns:
            per_model[m] = 0
    per_model = per_model[MODEL_ORDER]
    per_model.columns = [f"errors_{m}" for m in MODEL_ORDER]
    summary = per_model.copy()
    summary["errors_total"] = summary.sum(axis=1)
    summary["times_in_test"] = test_counts.reindex(summary.index).fillna(0).astype(int)
    summary["n_seeds"] = n_seeds
    summary = summary.reset_index()
    summary.insert(
        1, "true_class", [ds.class_names[i] for i in ds.y[summary["sample_index"]]]
    )

    n_show = min(6, len(ds.feature_names))
    feat = pd.DataFrame(
        ds.X[summary["sample_index"].to_numpy()][:, :n_show],
        columns=ds.feature_names[:n_show],
    )
    summary = pd.concat([summary, feat], axis=1)
    summary = summary.sort_values(
        ["errors_total", "sample_index"], ascending=[False, True]
    ).reset_index(drop=True)
    return errors_long, summary

"""由 results/summary 中的汇总结果生成图形。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import MODEL_LABELS_ZH, MODEL_ORDER, setup_matplotlib

COLORS = {"DecisionTree": "#4C72B0", "KNN": "#DD8452", "SVM-RBF": "#55A868"}


def plot_main(summary: pd.DataFrame, dataset: str, out: Path) -> Path:
    """主对比柱状图：Accuracy、Macro-F1、F1(恶性)、训练/预测时间（测试集）。"""
    setup_matplotlib()
    import matplotlib.pyplot as plt

    models = summary["model"].tolist()
    labels = [MODEL_LABELS_ZH.get(m, m) for m in models]
    colors = [COLORS.get(m, "gray") for m in models]

    panels = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1")]
    if summary["f1_binary_malignant_mean"].notna().all():
        panels.append(("f1_binary_malignant", "F1(恶性为正类)"))
    panels += [("train_time_ms", "训练时间 (ms)"), ("predict_time_ms", "预测时间 (ms)")]

    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 4.2))
    for ax, (col, title) in zip(np.atleast_1d(axes), panels, strict=True):
        means = summary[f"{col}_mean"].to_numpy()
        stds = summary[f"{col}_std"].fillna(0).to_numpy()
        ax.bar(labels, means, yerr=stds, capsize=4, color=colors)
        ax.set_title(title)
        if col.startswith(("accuracy", "f1")):
            lo = max(0.0, float(np.min(means - stds)) - 0.05)
            ax.set_ylim(lo, 1.005)
        for i, (m, s) in enumerate(zip(means, stds, strict=True)):
            txt = f"{m:.3f}" if col.startswith(("accuracy", "f1")) else f"{m:.2f}"
            ax.text(i, m + s, txt, ha="center", va="bottom", fontsize=9)
        ax.tick_params(axis="x", labelrotation=15)
    n = int(summary["n_seeds"].iloc[0])
    fig.suptitle(
        f"{dataset}：决策树 / KNN / SVM(RBF) 主对比 · 测试集"
        f"（{n} 个种子，误差棒 = 标准差）"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_confusion(
    preds: pd.DataFrame, class_names: list[str], dataset: str, out: Path
) -> Path:
    """按模型汇总所有种子的测试集预测，画混淆矩阵。"""
    setup_matplotlib()
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    models = [m for m in MODEL_ORDER if m in set(preds["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 4))
    k = len(class_names)
    for ax, m in zip(np.atleast_1d(axes), models, strict=True):
        sub = preds[preds["model"] == m]
        cm = confusion_matrix(sub["y_true"], sub["y_pred"], labels=list(range(k)))
        ax.imshow(cm, cmap="Blues")
        for i in range(k):
            for j in range(k):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                )
        ax.set_xticks(range(k), class_names)
        ax.set_yticks(range(k), class_names)
        ax.set_xlabel("预测")
        ax.set_ylabel("真实")
        ax.set_title(MODEL_LABELS_ZH.get(m, m))
    fig.suptitle(
        f"{dataset}：测试集混淆矩阵（{preds['seed'].nunique()} 个种子的测试集合并）"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_param(
    val_summary: pd.DataFrame,
    model: str,
    param: str,
    dataset: str,
    out: Path,
    selected_value: str | None = None,
) -> Path:
    """参数实验曲线：横轴为超参数，纵轴为**验证集**指标；标出验证集选定值。"""
    setup_matplotlib()
    import matplotlib.pyplot as plt

    sub = val_summary[val_summary["model"] == model].copy()
    xs = [
        ("不限" if (pd.isna(v) or str(v) == "None") else str(v))
        for v in sub["param_value"]
    ]
    x = np.arange(len(xs))

    fig, ax1 = plt.subplots(figsize=(7.2, 4.4))
    ax1.errorbar(
        x,
        sub["accuracy_mean"],
        yerr=sub["accuracy_std"].fillna(0),
        marker="o",
        capsize=3,
        label="验证集 Accuracy",
        color="#4C72B0",
    )
    ax1.errorbar(
        x,
        sub["f1_macro_mean"],
        yerr=sub["f1_macro_std"].fillna(0),
        marker="s",
        capsize=3,
        label="验证集 Macro-F1",
        color="#DD8452",
    )
    values = sub["param_value"].astype(str).tolist()
    if selected_value is not None and str(selected_value) in values:
        pos = values.index(str(selected_value))
        ax1.axvline(
            pos,
            color="#C44E52",
            ls=":",
            lw=2,
            label=f"验证集选定 {param}={xs[pos]}",
        )
    ax1.set_xticks(x, xs)
    ax1.set_xlabel(param)
    ax1.set_ylabel("验证集指标（均值 ± 标准差）")
    lo = float(sub[["accuracy_mean", "f1_macro_mean"]].min().min()) - 0.08
    ax1.set_ylim(max(0, lo), 1.02)

    ax2 = ax1.twinx()
    ax2.plot(
        x,
        sub["train_time_ms_mean"] + sub["predict_time_ms_mean"],
        marker="^",
        ls="--",
        color="#55A868",
        label="训练+预测时间 (ms)",
    )
    ax2.set_ylabel("训练+预测时间 (ms)")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=9)
    ax1.set_title(
        f"{dataset}：{MODEL_LABELS_ZH.get(model, model)} 参数实验（{param}，仅验证集）"
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

"""实验流程：主对比、参数实验（验证集扫参与选参）、测试集终评。

职责划分（课程工程规范 5.1）：
    train  拟合模型与 StandardScaler
    val    参数实验扫参、选择超参数
    test   主对比与终评；不参与任何调参或模型选择
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ExperimentConfig, ParamScan
from .data import Dataset, SplitIndices, split_table, stratified_train_val_test_split
from .evaluate import (
    METRIC_COLS,
    build_error_tables,
    fit_and_score,
    summarize,
    train_val_union,
)
from .plotting import plot_confusion, plot_main, plot_param
from .utils import MODEL_ORDER, env_info, rel, set_seed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OutputDirs:
    """结果输出目录。"""

    raw: Path
    summary: Path
    figures: Path

    @classmethod
    def from_root(cls, root: Path) -> OutputDirs:
        return cls(
            raw=root / "results" / "raw",
            summary=root / "results" / "summary",
            figures=root / "figures",
        )

    def ensure(self) -> None:
        for d in (self.raw, self.summary, self.figures):
            d.mkdir(parents=True, exist_ok=True)


def make_splits(ds: Dataset, cfg: ExperimentConfig) -> list[SplitIndices]:
    """为每个种子生成分层 train/val/test 划分。"""
    return [
        stratified_train_val_test_split(
            ds.y, seed, cfg.split.test_size, cfg.split.val_size
        )
        for seed in cfg.seeds
    ]


def _save_csv(df: pd.DataFrame, path: Path, outputs: list[Path]) -> None:
    df.to_csv(path, index=False, encoding="utf-8-sig")
    outputs.append(path)


def _write_run_metadata(
    path: Path,
    experiment: str,
    ds: Dataset,
    cfg: ExperimentConfig,
    splits: list[SplitIndices],
    command: str,
    extra: dict[str, Any] | None = None,
) -> None:
    """记录实验元数据：数据、划分、种子、环境、参数（满足可追溯要求）。"""
    meta: dict[str, Any] = {
        "experiment": experiment,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": command,
        "config_file": rel(cfg.config_path) if cfg.config_path else None,
        "dataset": {
            "name": ds.name,
            "source": ds.source,
            "n_samples": int(len(ds.y)),
            "n_features": int(ds.X.shape[1]),
            "class_counts": {
                ds.class_names[i]: int(c)
                for i, c in enumerate(np.bincount(ds.y, minlength=ds.n_classes))
            },
        },
        "split": {
            "method": "stratified train/val/test (sklearn train_test_split, 两次)",
            "test_size": cfg.split.test_size,
            "val_size": cfg.split.val_size,
            "per_seed_sizes": {
                str(sp.seed): {
                    "train": int(len(sp.train)),
                    "val": int(len(sp.val)),
                    "test": int(len(sp.test)),
                }
                for sp in splits
            },
        },
        "seeds": cfg.seeds,
        "default_model_params": cfg.model_params,
        "environment": env_info(),
    }
    if extra:
        meta.update(extra)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def readable_table(summary: pd.DataFrame, is_binary: bool) -> pd.DataFrame:
    """把汇总结果整理成“均值 ± 标准差”的可读主表。"""

    def pm(col: str, digits: int) -> list[str]:
        return [
            f"{m:.{digits}f} ± {s:.{digits}f}"
            for m, s in zip(summary[f"{col}_mean"], summary[f"{col}_std"], strict=True)
        ]

    table = pd.DataFrame(
        {
            "方法": [
                ("基线 " if m == "DecisionTree" else "对照 ") + m
                for m in summary["model"]
            ],
            "Accuracy": pm("accuracy", 4),
            "Macro-F1": pm("f1_macro", 4),
        }
    )
    if is_binary:
        table["F1(恶性为正类)"] = pm("f1_binary_malignant", 4)
    table["训练时间(ms)"] = pm("train_time_ms", 3)
    table["预测时间(ms)"] = pm("predict_time_ms", 3)
    table["重复次数"] = summary["n_seeds"].to_numpy()
    return table


def run_main_comparison(
    ds: Dataset, cfg: ExperimentConfig, dirs: OutputDirs, command: str = ""
) -> dict[str, Any]:
    """主对比：三种方法使用配置中预先声明的默认超参数。

    每个种子：在 train+val 上拟合（scaler 同样只在 train+val 上 fit），在 test 上评估。
    验证集在主对比中不用于任何选择，只是作为训练数据的一部分。
    """
    dirs.ensure()
    splits = make_splits(ds, cfg)
    logger.info(
        "主对比：dataset=%s seeds=%s test_size=%.2f val_size=%.2f",
        ds.name,
        cfg.seeds,
        cfg.split.test_size,
        cfg.split.val_size,
    )
    rows, preds_all = [], []
    for sp in splits:
        set_seed(sp.seed)
        fit_idx = train_val_union(sp)
        for m in MODEL_ORDER:
            row, preds = fit_and_score(
                ds,
                m,
                cfg.model_params,
                sp.seed,
                fit_idx,
                sp.test,
                fit_split="train+val",
                eval_split="test",
                experiment="main",
                timing_repeats=cfg.timing_repeats,
            )
            rows.append(row)
            preds_all.append(preds)

    runs = pd.DataFrame(rows)
    preds = pd.concat(preds_all, ignore_index=True)
    summary = summarize(runs, group_cols=("dataset", "model"))
    errors_long, error_summary = build_error_tables(ds, preds)
    table = readable_table(summary, ds.is_binary)

    d = ds.name
    outputs: list[Path] = []
    _save_csv(runs, dirs.raw / f"main_runs_{d}.csv", outputs)
    _save_csv(preds, dirs.raw / f"main_test_predictions_{d}.csv", outputs)
    _save_csv(errors_long, dirs.raw / f"misclassified_{d}.csv", outputs)
    _save_csv(
        pd.DataFrame(split_table(ds.y, splits)),
        dirs.raw / f"splits_{d}.csv",
        outputs,
    )
    _save_csv(summary, dirs.summary / f"main_summary_{d}.csv", outputs)
    _save_csv(table, dirs.summary / f"main_table_{d}.csv", outputs)
    _save_csv(error_summary, dirs.summary / f"error_samples_{d}.csv", outputs)
    outputs.append(plot_main(summary, d, dirs.figures / f"main_comparison_{d}.png"))
    outputs.append(
        plot_confusion(preds, ds.class_names, d, dirs.figures / f"confusion_{d}.png")
    )
    meta_path = dirs.summary / f"run_metadata_main_{d}.json"
    _write_run_metadata(meta_path, "main", ds, cfg, splits, command)
    outputs.append(meta_path)

    return {
        "runs": runs,
        "summary": summary,
        "table": table,
        "error_summary": error_summary,
        "outputs": outputs,
    }


def _param_label(value: Any) -> str:
    return "None" if value is None else str(value)


def select_best_params(
    val_summary: pd.DataFrame, scans: list[ParamScan], metric: str
) -> pd.DataFrame:
    """仅根据验证集汇总结果，为每个模型选出最优超参数。

    选择规则：验证集 ``metric`` 均值最大；并列时依次比较验证集 Accuracy 均值、
    候选列表中更靠前（通常更简单）的取值。函数不接收任何测试集结果。

    Args:
        val_summary: 参数实验在验证集上的汇总，需含 ``model``、``param_value``、
            ``{metric}_mean``、``accuracy_mean`` 列。
        scans: 各模型的候选参数列表（决定并列时的先后顺序）。
        metric: 选择依据的指标名，如 ``"f1_macro"``。
    """
    selected = []
    for scan in scans:
        sub = val_summary[val_summary["model"] == scan.model].copy()
        order = {_param_label(v): i for i, v in enumerate(scan.values)}
        sub["_order"] = sub["param_value"].map(order)
        sub = sub.sort_values(
            [f"{metric}_mean", "accuracy_mean", "_order"],
            ascending=[False, False, True],
            kind="stable",
        )
        best = sub.iloc[0]
        selected.append(
            {
                "model": scan.model,
                "param_name": scan.param,
                "selected_value": best["param_value"],
                "selection_metric": f"val_{metric}",
                "val_metric_mean": best[f"{metric}_mean"],
                "val_accuracy_mean": best["accuracy_mean"],
            }
        )
    return pd.DataFrame(selected)


def _parse_value(text: str) -> Any:
    if text == "None":
        return None
    try:
        return int(text)
    except ValueError:
        return float(text)


def run_param_experiment(
    ds: Dataset,
    cfg: ExperimentConfig,
    dirs: OutputDirs,
    models: list[str] | None = None,
    command: str = "",
) -> dict[str, Any]:
    """参数实验：在验证集上扫参、选参，然后用选定参数在测试集上终评一次。

    1. 扫参：每个候选值、每个种子，在 train 上拟合，在 **val** 上评估 → 趋势图。
    2. 选参：按验证集 ``selection_metric`` 均值选出每个模型的最优值。
    3. 终评：冻结选定参数，每个种子在 train+val 上重新拟合，在 **test** 上评估一次。
    """
    dirs.ensure()
    scans = [s for s in cfg.param_scans if models is None or s.model in models]
    splits = make_splits(ds, cfg)
    logger.info(
        "参数实验：dataset=%s seeds=%s 选择依据=val_%s",
        ds.name,
        cfg.seeds,
        cfg.selection_metric,
    )

    rows = []
    for scan in scans:
        for v in scan.values:
            for sp in splits:
                set_seed(sp.seed)
                row, _ = fit_and_score(
                    ds,
                    scan.model,
                    cfg.model_params,
                    sp.seed,
                    sp.train,
                    sp.val,
                    fit_split="train",
                    eval_split="val",
                    experiment="param_val",
                    timing_repeats=cfg.timing_repeats,
                    **{scan.param: v},
                )
                row["param_name"] = scan.param
                row["param_value"] = _param_label(v)
                rows.append(row)
    val_runs = pd.DataFrame(rows)
    val_summary = summarize(
        val_runs, group_cols=("dataset", "model", "param_name", "param_value")
    )
    order = [(s.model, _param_label(v)) for s in scans for v in s.values]
    val_summary["_order"] = [
        order.index((m, v))
        for m, v in zip(val_summary["model"], val_summary["param_value"], strict=True)
    ]
    val_summary = (
        val_summary.sort_values("_order", kind="stable")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    selected = select_best_params(val_summary, scans, cfg.selection_metric)
    logger.info("验证集选定参数：\n%s", selected.to_string(index=False))

    # 终评：默认参数 vs 验证集选定参数，均在 train+val 上拟合、test 上评估
    final_rows = []
    for sp in splits:
        set_seed(sp.seed)
        fit_idx = train_val_union(sp)
        for _, sel in selected.iterrows():
            m = sel["model"]
            variants = {
                "default": {},
                "val_selected": {
                    sel["param_name"]: _parse_value(sel["selected_value"])
                },
            }
            for variant, overrides in variants.items():
                row, _ = fit_and_score(
                    ds,
                    m,
                    cfg.model_params,
                    sp.seed,
                    fit_idx,
                    sp.test,
                    fit_split="train+val",
                    eval_split="test",
                    experiment="final_test",
                    timing_repeats=cfg.timing_repeats,
                    **overrides,
                )
                row["variant"] = variant
                row["param_name"] = sel["param_name"]
                final_rows.append(row)
    final_runs = pd.DataFrame(final_rows)
    final_summary = summarize(final_runs, group_cols=("dataset", "model", "variant"))
    variant_order = {"default": 0, "val_selected": 1}
    model_order = {m: i for i, m in enumerate(MODEL_ORDER)}
    final_summary = (
        final_summary.assign(
            _m=final_summary["model"].map(model_order),
            _v=final_summary["variant"].map(variant_order),
        )
        .sort_values(["_m", "_v"], kind="stable")
        .drop(columns=["_m", "_v"])
        .reset_index(drop=True)
    )

    d = ds.name
    outputs: list[Path] = []
    _save_csv(val_runs, dirs.raw / f"param_val_runs_{d}.csv", outputs)
    _save_csv(val_summary, dirs.summary / f"param_val_summary_{d}.csv", outputs)
    _save_csv(selected, dirs.summary / f"selected_params_{d}.csv", outputs)
    _save_csv(final_runs, dirs.raw / f"final_test_runs_{d}.csv", outputs)
    _save_csv(final_summary, dirs.summary / f"final_test_summary_{d}.csv", outputs)
    for scan in scans:
        sel_val = selected.loc[selected["model"] == scan.model, "selected_value"].iloc[
            0
        ]
        outputs.append(
            plot_param(
                val_summary,
                scan.model,
                scan.param,
                d,
                dirs.figures / f"param_{scan.model}_{d}.png",
                selected_value=sel_val,
            )
        )
    meta_path = dirs.summary / f"run_metadata_param_{d}.json"
    _write_run_metadata(
        meta_path,
        "param",
        ds,
        cfg,
        splits,
        command,
        extra={
            "selection_metric": f"val_{cfg.selection_metric}",
            "param_scans": [
                {"model": s.model, "param": s.param, "values": s.values} for s in scans
            ],
            "selected_params": selected.to_dict(orient="records"),
        },
    )
    outputs.append(meta_path)

    return {
        "val_runs": val_runs,
        "val_summary": val_summary,
        "selected": selected,
        "final_runs": final_runs,
        "final_summary": final_summary,
        "outputs": outputs,
    }


__all__ = [
    "METRIC_COLS",
    "OutputDirs",
    "make_splits",
    "readable_table",
    "run_main_comparison",
    "run_param_experiment",
    "select_best_params",
]

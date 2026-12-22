"""命令行入口。

用法（在仓库根目录，已 ``pip install -e ".[dev]"``）::

    python -m ai_project main
    python -m ai_project param
    python -m ai_project main --dataset wine
    python -m ai_project param --config configs/default.yaml --seeds 0 1 42
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from .config import SUPPORTED_DATASETS, load_config
from .data import load_dataset
from .experiments import OutputDirs, run_main_comparison, run_param_experiment
from .utils import MODEL_ORDER, env_info, find_project_root, rel, setup_logging

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m ai_project",
        description="决策树 / KNN / SVM(RBF) 在公开表格数据上的分类性能与效率比较",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("main", "主对比：默认超参数，train+val 训练，test 评估"),
        ("param", "参数实验：val 扫参与选参，再用选定参数在 test 上终评一次"),
    ):
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument(
            "--config",
            type=Path,
            default=None,
            help="配置文件（默认 configs/default.yaml）",
        )
        p.add_argument(
            "--dataset",
            choices=SUPPORTED_DATASETS,
            default=None,
            help="覆盖配置中的数据集",
        )
        p.add_argument(
            "--seeds", nargs="+", type=int, default=None, help="覆盖配置中的种子列表"
        )
        p.add_argument(
            "--output-root",
            type=Path,
            default=None,
            help="结果输出根目录（默认仓库根目录）",
        )
        if name == "param":
            p.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=None)
    return parser


def _apply_overrides(args: argparse.Namespace):
    cfg = load_config(args.config)
    if args.dataset or args.seeds:
        from dataclasses import replace

        cfg = replace(
            cfg,
            dataset=args.dataset or cfg.dataset,
            seeds=args.seeds or cfg.seeds,
        )
    return cfg


def _print_outputs(outputs: list[Path], root: Path) -> None:
    print("\n[输出文件]")
    for p in outputs:
        print("  ", rel(p, root))


def main(argv: list[str] | None = None) -> int:
    """CLI 主函数。

    Returns:
        进程退出码，0 表示成功。
    """
    setup_logging()
    args = build_parser().parse_args(argv)
    cfg = _apply_overrides(args)
    root = args.output_root or find_project_root()
    dirs = OutputDirs.from_root(root)
    ds = load_dataset(cfg.dataset)
    command = "python -m ai_project " + " ".join(
        argv if argv is not None else sys.argv[1:]
    )

    env = env_info()
    logger.info("数据: %s（样本 %d，特征 %d）", ds.source, len(ds.y), ds.X.shape[1])
    logger.info("环境: %s", " | ".join(f"{k} {v}" for k, v in env.items()))

    if args.command == "main":
        result = run_main_comparison(ds, cfg, dirs, command=command)
        print(f"\n=== 主对比结果 · 测试集（{len(cfg.seeds)} 个种子，均值 ± 标准差）===")
        print(result["table"].to_string(index=False))
        cols = ["seed", "model", "accuracy", "f1_macro"]
        if ds.is_binary:
            cols.append("f1_binary_malignant")
        cols.append("n_errors")
        print("\n=== 每个种子的测试集原始结果 ===")
        print(result["runs"][cols].round(4).to_string(index=False))
        err = result["error_summary"]
        show = ["sample_index", "true_class"]
        show += [c for c in err.columns if c.startswith("errors_")] + ["times_in_test"]
        print("\n=== 测试集易错样本 Top 5（按被分错总次数）===")
        print(err[show].head(5).to_string(index=False))
        _print_outputs(result["outputs"], root)
        return 0

    result = run_param_experiment(ds, cfg, dirs, models=args.models, command=command)
    val_summary = result["val_summary"]
    print(f"\n=== 参数实验 · 验证集（{len(cfg.seeds)} 个种子，均值 ± 标准差）===")
    for m in val_summary["model"].drop_duplicates():
        sub = val_summary[val_summary["model"] == m]
        t = pd.DataFrame(
            {
                sub["param_name"].iloc[0]: sub["param_value"].to_numpy(),
                "val Accuracy": [
                    f"{a:.4f} ± {s:.4f}"
                    for a, s in zip(
                        sub["accuracy_mean"], sub["accuracy_std"], strict=True
                    )
                ],
                "val Macro-F1": [
                    f"{a:.4f} ± {s:.4f}"
                    for a, s in zip(
                        sub["f1_macro_mean"], sub["f1_macro_std"], strict=True
                    )
                ],
            }
        )
        print(f"\n[{m}]")
        print(t.to_string(index=False))

    print("\n=== 依据验证集选定的超参数 ===")
    print(result["selected"].round(4).to_string(index=False))

    fs = result["final_summary"]
    t = pd.DataFrame(
        {
            "方法": fs["model"],
            "参数方案": fs["variant"].map(
                {"default": "默认", "val_selected": "验证集选定"}
            ),
            "test Accuracy": [
                f"{a:.4f} ± {s:.4f}"
                for a, s in zip(fs["accuracy_mean"], fs["accuracy_std"], strict=True)
            ],
            "test Macro-F1": [
                f"{a:.4f} ± {s:.4f}"
                for a, s in zip(fs["f1_macro_mean"], fs["f1_macro_std"], strict=True)
            ],
        }
    )
    print("\n=== 测试集终评（train+val 重新训练，test 只评估一次）===")
    print(t.to_string(index=False))
    _print_outputs(result["outputs"], root)
    return 0

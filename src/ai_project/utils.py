"""公共工具：路径、随机性控制、日志、绘图字体、环境信息。"""

from __future__ import annotations

import logging
import platform
import random
from importlib import metadata
from pathlib import Path

import numpy as np

MODEL_ORDER: list[str] = ["DecisionTree", "KNN", "SVM-RBF"]
MODEL_LABELS_ZH: dict[str, str] = {
    "DecisionTree": "决策树(基线)",
    "KNN": "KNN",
    "SVM-RBF": "SVM(RBF)",
}

logger = logging.getLogger(__name__)


def find_project_root(start: Path | None = None) -> Path:
    """向上查找包含 ``pyproject.toml`` 的目录，作为仓库根目录。

    依次从当前工作目录和本文件所在目录向上查找，因此在仓库内任意子目录运行命令，
    或把仓库放在任何位置，都能得到相对路径基准；代码中不写死绝对路径。

    Args:
        start: 起始目录，默认当前工作目录。

    Returns:
        仓库根目录路径。找不到 ``pyproject.toml`` 时返回起始目录。
    """
    candidates = [start or Path.cwd(), Path(__file__).resolve().parent]
    for base in candidates:
        base = base.resolve()
        for directory in (base, *base.parents):
            if (directory / "pyproject.toml").is_file():
                return directory
    return (start or Path.cwd()).resolve()


def set_seed(seed: int) -> None:
    """固定 Python 与 NumPy 的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)


def rel(path: Path, root: Path | None = None) -> str:
    """把路径写成相对仓库根目录的形式，便于 README / 报告引用。"""
    root = root or find_project_root()
    try:
        return str(Path(path).resolve().relative_to(root))
    except ValueError:
        return str(path)


def setup_logging(level: int = logging.INFO) -> None:
    """配置根日志：记录阶段、参数摘要与输出文件。"""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def setup_matplotlib() -> None:
    """使用无界面后端，并尽量启用中文字体。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in [
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "WenQuanYi Micro Hei",
        "SimHei",
        "Microsoft YaHei",
    ]:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def env_info() -> dict[str, str]:
    """返回 Python、核心依赖版本与操作系统信息，用于实验记录。"""
    info = {"python": platform.python_version()}
    for pkg in ["scikit-learn", "pandas", "numpy", "matplotlib", "PyYAML"]:
        try:
            info[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            info[pkg] = "not installed"
    info["os"] = f"{platform.system()} {platform.release()} {platform.machine()}"
    return info

# 公开表格数据上决策树、KNN 与 SVM 的分类性能与效率比较

《人工智能》期末课程项目 · 华南农业大学 · 学号 202538210219

在**相同的 train/val/test 划分、相同的标准化、相同的随机种子**下，比较三种经典分类方法的分类性能与计算效率，并在**验证集**上做参数实验、在**测试集**上做最终评估。

| 角色 | 方法 | 实现 |
|---|---|---|
| 基线 | 决策树 | `sklearn.tree.DecisionTreeClassifier` |
| 对照 | K 近邻 | `sklearn.neighbors.KNeighborsClassifier` |
| 对照 | 支持向量机（RBF 核） | `sklearn.svm.SVC(kernel="rbf")` |

## 功能与方法

- **主对比** `python -m ai_project main`：三种方法使用配置中预先声明的默认超参数，在 train+val 上训练，在 **test** 上评估。
- **参数实验** `python -m ai_project param`：
  1. 在 train 上训练，在 **val** 上扫描超参数（决策树 `max_depth`、KNN `n_neighbors`、SVM `C`），得到验证集趋势图；
  2. 按**验证集** Macro-F1 均值选择每个模型的最优超参数；
  3. 冻结选定参数，在 train+val 上重新训练，在 **test** 上终评一次，并与默认参数比较。

测试集不参与扫参和选参（课程工程规范：“测试集不能用于调参或模型选择”）。

## 项目结构

```
ai-course-project/
├── .github/
│   ├── workflows/ci.yml            CI：ruff check、ruff format --check、pytest、冒烟运行
│   └── PULL_REQUEST_TEMPLATE.md
├── configs/default.yaml            单一配置源：数据集、种子、划分比例、默认超参、扫描范围
├── data/README.md                  数据来源、规模、许可、划分规则与防泄漏措施
├── docs/
│   ├── architecture.md             代码结构
│   ├── experiments.md              实验协议、指标定义、实验记录
│   ├── 开题表.md / 开题表.docx
├── src/ai_project/                 业务代码包
│   ├── cli.py / __main__.py         命令行入口
│   ├── config.py  data.py  models.py  evaluate.py  experiments.py  plotting.py  utils.py
├── tests/
│   ├── unit/                       划分、指标、选参规则、配置校验
│   └── integration/                端到端冒烟测试
├── results/
│   ├── raw/                        逐次运行原始输出（默认不提交，可由命令重新生成）
│   └── summary/                    汇总表、选定参数、实验元数据（保留）
├── figures/                        图形（由脚本生成，保留）
├── .gitignore
├── LICENSE                         MIT
├── pyproject.toml                  项目元数据、依赖（运行 / dev 分组）、ruff 与 pytest 配置
└── README.md
```

## 环境要求

- Python ≥ 3.11（CI 在 3.11、3.12 上检查；本机在 3.13.5 上验证通过）
- CPU 即可，无需 GPU

## 安装

```bash
cd ai-course-project
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS / WSL: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

依赖以 `pyproject.toml` 为准：运行依赖 scikit-learn、pandas、numpy、matplotlib、PyYAML；开发依赖 pytest、pytest-cov、ruff。

## 数据准备

无需下载。两个数据集都随 scikit-learn 安装：主数据集 Breast Cancer Wisconsin (Diagnostic)（569 样本、30 特征、二分类），补充数据集 Wine（178 样本、13 特征、三分类）。详见 `data/README.md`。

## 快速开始

```bash
# 主对比
python -m ai_project main

# 参数实验（验证集扫参/选参 → 测试集终评）
python -m ai_project param

# 换成 Wine
python -m ai_project main  --dataset wine
python -m ai_project param --dataset wine

# 帮助
python -m ai_project --help
python -m ai_project param --help
```

## 评估与测试

```bash
ruff check .
ruff format --check .
pytest -q
```

## 数据职责与公平协议

| 子集 | 比例 | 用途 |
|---|---|---|
| train | 60% | 拟合模型与 StandardScaler |
| val | 20% | 参数实验：扫参、选参 |
| test | 20% | 最终评估：主对比、终评 |

- 每个种子做一次分层三划分，三种方法共用；默认种子 `[0, 1, 42]`，全部结果保留。
- `StandardScaler` 只在用于拟合模型的数据上 `fit`（参数扫描：train；主对比与终评：train+val）。
- 主对比的默认超参数在配置中预先声明，不根据测试集调整。
- 计时：训练、预测各重复 7 次取中位数（毫秒）；小数据集上只宜比较数量级。

## 主要结果（breast_cancer，种子 0/1/42，均值 ± 标准差）

主对比，**测试集**：

| 方法 | Accuracy | Macro-F1 | F1(恶性为正类) |
|---|---|---|---|
| 决策树（基线） | 0.9386 ± 0.0263 | 0.9348 ± 0.0272 | 0.9190 ± 0.0324 |
| KNN | 0.9620 ± 0.0101 | 0.9587 ± 0.0109 | 0.9470 ± 0.0138 |
| SVM(RBF) | 0.9766 ± 0.0101 | 0.9748 ± 0.0108 | 0.9681 ± 0.0136 |

参数实验：验证集选定 max_depth=5、n_neighbors=3、C=10；测试集终评 Accuracy 分别为 0.9415、0.9708、0.9649（默认参数为 0.9386、0.9620、0.9766）。SVM 在验证集上选到 C=10，但测试集上略低于默认 C=1，说明小验证集上的选参不一定带来测试集提升。

分类指标在相同环境下固定种子可完全复现；时间指标随机器变化。

## 输出文件

```
results/raw/splits_<数据集>.csv                 逐样本 train/val/test 归属
results/raw/main_runs_<数据集>.csv              主对比：每个 (种子, 方法) 的测试集指标
results/raw/main_test_predictions_<数据集>.csv  主对比：测试集逐样本预测
results/raw/misclassified_<数据集>.csv          测试集上所有分错的 (方法, 种子, 样本)
results/raw/param_val_runs_<数据集>.csv         参数实验：验证集逐次结果
results/raw/final_test_runs_<数据集>.csv        终评：测试集逐次结果（默认 vs 验证集选定）
results/summary/main_table_<数据集>.csv         主对比可读表（均值 ± 标准差）
results/summary/error_samples_<数据集>.csv      测试集易错样本汇总
results/summary/param_val_summary_<数据集>.csv  参数实验验证集汇总
results/summary/selected_params_<数据集>.csv    依据验证集选定的超参数
results/summary/final_test_summary_<数据集>.csv 测试集终评汇总
results/summary/run_metadata_<实验>_<数据集>.json 实验记录（数据、划分、种子、环境、参数）
figures/main_comparison_<数据集>.png            主对比柱状图（测试集）
figures/confusion_<数据集>.png                  测试集混淆矩阵
figures/param_<方法>_<数据集>.png               验证集参数曲线（标出选定值）
```

**结果文件策略**：`results/raw/` 可由命令重新生成，已加入 `.gitignore`；`results/summary/` 与 `figures/` 体积很小，保留在仓库中便于报告引用和复查。

## 已知限制

- 数据集小，验证集与测试集各约 114 个样本，指标波动较大，需结合标准差解读。
- 参数实验每个模型只扫描一个超参数，未做多参数联合搜索。
- 图中中文依赖系统字体（Noto CJK / 微软雅黑 / 黑体），缺失时可能显示为方框，不影响数值。
- Git 分支、Pull Request、GitHub 上的 CI 运行需要把仓库推送到 GitHub 后才能体现。

## 数据与第三方代码来源

- 数据：scikit-learn 内置数据集，原始来源 UCI Machine Learning Repository。
- 算法实现：scikit-learn 的 `DecisionTreeClassifier`、`KNeighborsClassifier`、`SVC`、`StandardScaler`、`train_test_split`。
- 项目代码在生成式 AI 辅助下编写与重构，需在 AI 使用声明中说明。

## 许可证

MIT，见 `LICENSE`。

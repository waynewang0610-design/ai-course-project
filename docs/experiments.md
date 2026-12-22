# 实验协议说明

## 1. 三个子集的职责

| 子集 | 比例（默认） | 职责 |
|---|---|---|
| train | 60% | 拟合模型与 StandardScaler |
| val | 20% | 参数实验：扫描与选择超参数 |
| test | 20% | 最终无偏评估（主对比、终评） |

## 2. 主对比 `python -m ai_project main`

- 三种方法使用 `configs/default.yaml` 中**预先声明**的默认超参数（决策树不限深度；KNN K=5；SVM C=1.0, gamma=scale）。
- 每个种子：在 **train+val** 上拟合（scaler 只在 train+val 上 fit），在 **test** 上评估。
- 输出：`results/summary/main_table_<数据集>.csv`（均值 ± 标准差）、`figures/main_comparison_<数据集>.png`、`figures/confusion_<数据集>.png`、测试集易错样本 `results/summary/error_samples_<数据集>.csv`。

## 3. 参数实验 `python -m ai_project param`

1. **扫参（验证集）**：每个候选超参数、每个种子，在 train 上拟合，在 **val** 上评估。曲线图 `figures/param_<方法>_<数据集>.png` 只画验证集指标。
2. **选参（验证集）**：按验证集 Macro-F1 均值最大选取；并列时依次比较验证集 Accuracy、候选列表中更靠前的取值。结果写入 `results/summary/selected_params_<数据集>.csv`。
3. **终评（测试集）**：冻结选定参数，每个种子在 train+val 上重新拟合，在 **test** 上评估一次，并与默认参数对比。结果写入 `results/summary/final_test_summary_<数据集>.csv`。

测试集不参与第 1、2 步。代码层面，选参函数 `select_best_params` 只接收验证集汇总表。

## 4. 实验记录

每次运行写 `results/summary/run_metadata_<实验>_<数据集>.json`，包含：命令、配置文件、数据来源与规模、划分方法与各子集大小、种子、默认超参数、环境（Python 与依赖版本、操作系统）；参数实验另记录扫描范围、选择依据与选定参数。

## 5. 指标

| 指标 | 定义 | 方向 |
|---|---|---|
| Accuracy | 预测正确的比例 | 越大越好 |
| Macro-F1 | 各类别 F1 的算术平均 | 越大越好 |
| F1(恶性) | 二分类，以 malignant=0 为正类的 F1 | 越大越好 |
| 训练时间 (ms) | `fit` 耗时，重复 7 次取中位数 | 越小越好 |
| 预测时间 (ms) | 对评估子集 `predict` 耗时，重复 7 次取中位数 | 越小越好 |

统计方式：3 个种子（0、1、42）的均值 ± 样本标准差（ddof=1）。

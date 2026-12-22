# 数据说明

本项目**不在仓库中保存数据文件**。两个数据集都随 scikit-learn 一起安装，由 `src/ai_project/data.py` 在运行时加载，无需联网、无需登录、无需手动下载。

| 数据集 | 加载方式 | 样本数 | 特征数 | 类别 | 原始来源 |
|---|---|---|---|---|---|
| Breast Cancer Wisconsin (Diagnostic)，主数据集 | `sklearn.datasets.load_breast_cancer` | 569 | 30（细胞核半径、纹理、周长、面积、光滑度等的均值 / 标准误 / 最差值） | malignant 恶性 212，benign 良性 357 | UCI Machine Learning Repository |
| Wine，补充数据集 | `sklearn.datasets.load_wine` | 178 | 13（化学成分） | class_0 59，class_1 71，class_2 48 | UCI Machine Learning Repository |

- 许可证：scikit-learn 以 BSD-3-Clause 分发；UCI 数据集按其页面说明用于研究与教学。
- 隐私：均为公开的匿名数值数据，不含个人身份信息。
- 版本：数据随安装的 scikit-learn 版本确定；每次运行的 scikit-learn 版本记录在 `results/summary/run_metadata_*.json`。

## 划分规则

- 每个随机种子做一次**分层** train / val / test 三划分（默认 60% / 20% / 20%，见 `configs/default.yaml` 的 `split`）。
- 逐样本的划分归属保存在 `results/raw/splits_<数据集>.csv`（列：seed, sample_index, split, label）。

| 子集 | 用途 |
|---|---|
| train | 拟合模型参数；拟合 `StandardScaler` |
| val | 参数实验：扫描超参数、选择最优超参数 |
| test | 方案确定后的最终评估：主对比、终评；**不用于调参或模型选择** |

## 防泄漏措施

- `StandardScaler` 只在用于拟合模型的那部分数据上 `fit`：参数扫描时为 train；主对比和终评时为 train+val。
- 超参数只根据验证集指标选择（`selected_params_*.csv` 中 `selection_metric` 以 `val_` 开头）。

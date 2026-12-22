# 代码结构说明

```
src/ai_project/
├── __init__.py      包说明与版本
├── __main__.py      python -m ai_project 入口
├── cli.py           命令行解析（子命令 main / param），面向用户的简短输出
├── config.py        读取 configs/default.yaml，校验并转为 ExperimentConfig
├── data.py          加载内置数据集；分层 train/val/test 三划分；划分归属表
├── models.py        构造 DecisionTree / KNN / SVM-RBF
├── evaluate.py      标准化、训练、计时、指标、汇总、易错样本整理
├── experiments.py   主对比、参数实验（验证集扫参/选参）、测试集终评、实验元数据
├── plotting.py      主对比柱状图、混淆矩阵、验证集参数曲线
└── utils.py         路径（相对仓库根目录）、随机种子、日志、中文字体、环境信息
```

调用关系：

```
cli ──> config.load_config
    ──> data.load_dataset
    ──> experiments.run_main_comparison ─┐
    ──> experiments.run_param_experiment ┴─> evaluate.fit_and_score ─> models.build_model
                                          └─> plotting.*
```

设计原则：
- 配置、依赖各自只有一份来源：`configs/default.yaml`、`pyproject.toml`。
- 数据、模型、评估、实验流程、绘图分模块；测试通过安装后的包导入 `ai_project`，不修改 `sys.path`。
- 阶段信息用 `logging` 记录，结果表格用 `print` 输出到终端。

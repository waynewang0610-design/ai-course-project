"""公开表格数据上决策树、KNN 与 SVM 的分类性能与效率比较。

子模块：
    config      读取 configs/default.yaml（单一配置源）并做校验
    data        加载 sklearn 内置数据集；分层 train/val/test 三划分
    models      构造三种分类器
    evaluate    标准化、训练、计时、指标、易错样本整理
    experiments 主对比、参数实验（验证集扫参/选参）、测试集终评
    plotting    由汇总结果生成图形
    cli         命令行入口：python -m ai_project {main,param}
"""

__version__ = "0.2.0"

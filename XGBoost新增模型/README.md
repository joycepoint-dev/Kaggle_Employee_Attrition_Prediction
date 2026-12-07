# XGBoost 新增主模型

这是新增的独立目录。**没有改动原有 `分步实现/` 和 `Notebook完整复现/`。**

项目定位：

- XGBoost：新增的主分类模型。
- 逻辑回归、决策树、随机森林：原有传统基线。
- 三种采样方案：原始比例、欠采样、过采样。
- 参数选择：训练集五折平均 AP。
- 最终评价：和原有模型完全相同的441人固定测试集。

本目录中的 `raw.csv`、`baseline_results.csv` 和 `baseline_predictions.csv` 都是独立副本。`run.py` 只读取当前目录，不跨目录调用原有项目的数据或代码。

运行方法：

```powershell
python run.py
```

也可以打开并从头运行 `XGBoost新增模型.ipynb`。Notebook 带有中文说明和注释，会一次完成数据处理、三种采样方案训练、参数搜索、模型保存、绘图及基线对比。

需要扩大随机搜索时：

```powershell
python run.py --search full
```

主要输出：

- `outputs/reports/结果说明.md`：XGBoost与最佳传统基线的结果。
- `outputs/tables/xgboost_results.csv`：三个XGBoost配置的指标。
- `outputs/tables/all_model_comparison.csv`：XGBoost和20个传统基线配置的汇总。
- `outputs/models/`：三套可重新加载的XGBoost模型及原生JSON模型。
- `outputs/plots/`：混淆矩阵、特征重要性以及主模型与基线的ROC/PR对比。

默认 `standard` 对每种采样方案随机搜索20组参数、执行五折验证，共300次交叉验证拟合。`full` 对每种采样方案搜索100组参数。

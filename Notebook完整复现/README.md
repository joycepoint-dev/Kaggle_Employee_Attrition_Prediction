# 员工离职预测：一个 Notebook 完成全部操作

主文件是 **[员工离职预测_完整复现.ipynb](员工离职预测_完整复现.ipynb)**。

它包含 53 个单元格，其中 31 个代码单元格，并配有中文说明、代码注释、模型参数解释及运行输出。所有业务代码都在 Notebook 中，不依赖之前“复现项目”的脚本或处理结果。

**已从全新内核顺序执行全部 31 个代码单元格，零错误。** 已完成 20 个模型配置，生成 49 张图片；主要指标与分步骤版本核验一致。Notebook 内保存了表格、文字输出及 11 张展开的图片。执行和核验记录在 `运行配置/execution_audit.json` 与 `运行配置/final_verification.json`。

## 内容

从本目录的原始 `raw.csv` 开始，顺序完成数据检查、清洗、固定训练测试划分、EDA、归一化、独热编码、欠采样、过采样、逻辑回归、决策树、随机森林、网格搜索、随机搜索、模型评价、保存及重新加载预测。

默认完成 20 个模型配置，包含原文给出的两组随机森林参数。和之前的版本采用相同的无重叠数据划分与训练集内交叉验证口径。默认 `standard` 是完整流程的较小参数搜索范围；将首个代码单元格中的 `SEARCH_MODE` 改为 `"full"` 可扩大搜索。本次保存的执行结果使用 `standard`。

## 打开与运行

1. 用 VS Code 或 Jupyter 打开本目录的 `.ipynb`。
2. 选择安装了 `requirements.txt` 中依赖的 **Python 3.12** 内核。
3. 确认工作目录为本文件夹；如果不是，按首个代码单元格的注释设置 `BASE`。
4. 点击 **重启内核并运行全部 / Restart Kernel and Run All**。

本机执行时使用的已准备解释器为：

```text
D:\program\kaggle员工离职预测\复现项目\00_运行配置\.venv\Scripts\python.exe
```

这里只复用 Python 运行环境，Notebook 不读取该目录的数据，也不导入其中的项目代码。你可以换成自己安装依赖的 Python。

在其他环境中，可以先执行：

```powershell
python -m pip install -r requirements.txt
```

若在 Notebook 内安装，请使用 `%pip install -r requirements.txt`，然后重启内核。JupyterLab 界面或 VS Code 的 Jupyter 扩展由你使用的编辑器提供，不属于建模依赖。

也可从命令行执行并保存整个 Notebook：

```powershell
python 运行配置/execute_notebook.py
```

这个执行入口自动使用当前 Python，启动全新内核，以本 Notebook 所在目录为工作目录，每完成一个单元格就保存真实输出。

## 文件安排

```text
Notebook完整复现/
├─ 员工离职预测_完整复现.ipynb   主文件：全部代码、中文注释和运行输出
├─ raw.csv                      原始数据副本，未做处理
├─ requirements.txt             依赖版本
├─ README.md
├─ outputs/
│  ├─ data/                     清洗、划分、编码及采样结果 CSV
│  ├─ plots/                    图片
│  ├─ tables/                   搜索过程、逐人预测和指标比较
│  ├─ models/                   预处理器、20 个模型和候选模型副本
│  └─ reports/                  结果说明、参数与验证记录
└─ 运行配置/                    可选的执行工具、维护脚本和运行记录
```

只需 Notebook、raw.csv 和依赖环境就能运行，`outputs/` 中的结果会重新生成。默认仅在 Notebook 内展开 EDA、最终比较和候选模型图片；每个模型的混淆矩阵和特征重要性仍完整保存。若希望全部在单元格中展开，将 `SHOW_ALL_MODEL_FIGURES` 改为 `True`。

快速结果入口：`outputs/reports/结果说明.md`、`outputs/tables/model_comparison.csv`。复用训练后的候选模型可加载 `outputs/models/selected_model.joblib`，Notebook 第 16 节给出完整代码。

`运行配置/build_notebook.py` 仅用于维护和重新生成 Notebook 源文件；**运行它会清空 Notebook 已保存的输出**，正常阅读和复跑不需要运行它。

原文出处、许可说明以及数据泄漏修正原因均在 Notebook 中保留。原始文件和之前的分步骤版本继续保留。

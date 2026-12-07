"""维护用：把下列有中文注释的单元格写成一个自包含 Notebook。运行会清空 Notebook 旧输出。"""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))

def code(text):
    cells.append(nbf.v4.new_code_cell(dedent(text).strip()))


md('''
# 员工离职预测：完整流程复现（中文注释版）

**使用方法：选择安装了依赖的 Python 内核，然后“重启内核并运行全部”。**

本 Notebook 从同文件夹的 `raw.csv` 开始，依次完成：数据检查 → 清洗 → 训练测试划分 → 探索性分析 → 归一化与独热编码 → 欠采样和过采样 → 逻辑回归 → 决策树 → 随机森林 → 调参 → 模型评估与保存。

全部业务代码都在本 Notebook 中，不导入旧项目中的 `.py` 文件，不读取旧项目的数据。只需保留本 Notebook、`raw.csv` 和依赖环境即可重新运行。图片在这里显示，也保存到 `outputs/plots/`；数据、表格、模型分别保存到 `outputs/data/`、`outputs/tables/`、`outputs/models/`。

默认 `standard` 执行 **20 个模型配置**，使用适合复跑的搜索范围；另外运行原文的两组随机森林最佳参数。若改成 `full`，会使用原文的大范围搜索，运行时间显著增加。当前交付的输出来自 `standard`。

**与原文的关键区别：**先划分固定测试集，预处理和采样只在训练数据及每个交叉验证训练折内学习，避免训练员工出现在测试集中。分数不强行对齐原文。
''')

md('''
## 0. 运行参数与输出目录

通常不用改代码。希望扩大参数搜索时，把 `SEARCH_MODE` 改成 `"full"`。`SHOW_ALL_MODEL_FIGURES` 只控制是否在 Notebook 中展开每个模型的图片，不影响训练和文件保存。

如果打开 Notebook 后工作目录不是本文件夹，请将 `BASE` 改为本 Notebook 所在文件夹的绝对路径。不要指向旧项目。
''')
code('''
# 路径和线程设置应先于数值计算库的导入执行。
from pathlib import Path
import os

BASE = Path.cwd().resolve()                  # Notebook 的工作目录
SEED = 42                                  # 固定随机种子，便于重复实验
SEARCH_MODE = "standard"                    # standard：完整流程；full：扩大搜索范围
CV_FOLDS = 5                               # 所有模型共用五折分层交叉验证
N_JOBS = 4                                 # 树模型搜索最多使用 4 个并行线程
SHOW_ALL_MODEL_FIGURES = False              # False 时仅汇总展示候选模型图片
TARGET = "Attrition"                        # 预测目标：1 离职，0 未离职
ROW_ID = "_row_id"                          # 仅用于审计的员工编号，不输入模型

assert SEARCH_MODE in {"standard", "full"}
assert (BASE / "raw.csv").is_file(), "请把工作目录设为本 Notebook 所在目录，确保这里有 raw.csv。"

# 所有生成文件都归入 outputs；原始 raw.csv 不会被覆盖。
OUTPUT = BASE / "outputs"
DATA = OUTPUT / "data"
TABLES = OUTPUT / "tables"
PLOTS = OUTPUT / "plots"
MODELS = OUTPUT / "models"
REPORTS = OUTPUT / "reports"
for folder in [DATA, TABLES, PLOTS, MODELS, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)

# 限制底层数值库的线程，避免多层并行让电脑负担过重。
for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"
os.environ["MPLCONFIGDIR"] = str(BASE / "运行配置" / ".mplconfig")
print("输入文件：", BASE / "raw.csv")
print("输出目录：", OUTPUT)
print("搜索模式：", SEARCH_MODE)
''')

md('''
### 导入依赖

首次缺少依赖时，可以在单独的单元格中执行 `%pip install -r requirements.txt`，再重启内核。下面不会自动联网安装包。
''')
code('''
# 数据处理与通用工具。
import hashlib
import importlib.metadata
import json
import math
import platform
import time
import numpy as np
import pandas as pd
import joblib

# 图像显示：inline 会把图像保存在 Notebook 输出中。
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns
from IPython.display import display, Markdown, Image
get_ipython().run_line_magic("matplotlib", "inline")

# 预处理、模型、参数搜索和评价指标。
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve, make_scorer)

# imblearn 的 Pipeline 可把“采样”放进每个训练折，避免验证信息泄漏。
from imblearn.pipeline import Pipeline as SamplingPipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from joblib import parallel_backend
from threadpoolctl import threadpool_limits

# 优先使用已安装的中文字体；数据字段名仍保留 CSV 原名，便于对照。
sns.set_theme(style="whitegrid", palette="deep")
available_fonts = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams["font.sans-serif"] = [name for name in
    ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"] if name in available_fonts]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.max_columns", 18)

# 保存主要库版本，方便以后定位环境差异。
versions = {name: importlib.metadata.version(name) for name in
    ["numpy", "pandas", "scikit-learn", "imbalanced-learn", "matplotlib", "seaborn", "joblib", "scipy"]}
display(pd.DataFrame(versions.items(), columns=["依赖", "版本"]))
''')
code('''
# 下面这些是通用辅助函数，所有定义都留在 Notebook 中。
def write_csv(frame, path):
    """保存 CSV；utf-8-sig 编码方便在 Excel 中显示中文。"""
    frame.to_csv(path, index=False, encoding="utf-8-sig")

def write_json(value, path):
    """保存参数和审计信息，并处理 NumPy 标量。"""
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert), encoding="utf-8")

def save_figure(filename, show=True):
    """图片总会保存；show 决定是否同时在单元格中展开。"""
    plt.savefig(PLOTS / filename, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    plt.close()

def split_xy(frame):
    """明确排除标签和员工编号，防止它们意外进入模型。"""
    return frame.drop(columns=[TARGET, ROW_ID]), frame[TARGET].astype(int)

def class_counts(frame, label):
    """同时给出两类数量和比例，方便比较采样前后。"""
    counts = frame[TARGET].value_counts().sort_index()
    return pd.DataFrame({"数据集": label, TARGET: counts.index,
                         "人数": counts.values, "比例": counts.values / len(frame)})

def markdown_table(frame):
    """生成结果报告用的 Markdown 表格，不额外依赖 tabulate。"""
    def text(value):
        return f"{value:.4f}" if isinstance(value, (float, np.floating)) else str(value).replace("|", "/")
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines += ["| " + " | ".join(text(value) for value in row) + " |"
              for row in frame.itertuples(index=False, name=None)]
    return "\\n".join(lines)
''')

md('''
## 1. 读取原始数据并检查质量

`raw.csv` 是原始 CSV 的同内容副本，没有经过清洗。先检查行列数、缺失值、重复记录、各字段类型及类别数量，不急着建模。
''')
code('''
# 本 Notebook 唯一外部数据输入就是当前目录中的 raw.csv。
raw_path = BASE / "raw.csv"
raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
raw = pd.read_csv(raw_path)

field_summary = pd.DataFrame({"字段": raw.columns, "类型": raw.dtypes.astype(str).values,
    "缺失数": raw.isna().sum().values, "不同值数量": raw.nunique().values})
quality = {"行数": len(raw), "列数": raw.shape[1], "缺失单元格": int(raw.isna().sum().sum()),
           "完全重复记录": int(raw.duplicated().sum()),
           "恒定字段": field_summary.loc[field_summary["不同值数量"] == 1, "字段"].tolist()}
write_csv(field_summary, TABLES / "01_field_summary.csv")
write_csv(raw.describe(include="all").reset_index(), TABLES / "01_descriptive_statistics.csv")
write_json(quality, REPORTS / "01_data_quality.json")
display(raw.head())
display(pd.DataFrame([quality]))
display(field_summary)
''')
code('''
# 原始标签是 Yes / No。饼图用于直观展示样本不平衡。
raw_counts = raw[TARGET].value_counts().rename_axis(TARGET).reset_index(name="人数")
raw_counts["比例"] = raw_counts["人数"] / len(raw)
write_csv(raw_counts, TABLES / "01_class_counts.csv")
display(raw_counts)
plt.figure(figsize=(6, 5))
plt.pie(raw_counts["人数"], labels=raw_counts[TARGET].map({"No": "未离职", "Yes": "已离职"}),
        autopct="%1.2f%%", startangle=90, colors=["#4776a8", "#e99a45"],
        wedgeprops={"edgecolor": "white"})
plt.title(f"原始数据离职比例（{len(raw)} 人）")
save_figure("01_attrition_distribution.png")
''')

md('''
## 2. 清洗数据

删除员工编号和三个恒定字段。为了检查训练集与测试集是否包含同一个员工，把员工编号另存为 `_row_id`，只用来追踪数据，**绝不把它作为预测特征**。

这个 CSV 没有缺失值，不额外删员工或制造“异常值清理”规则。后面的预处理器仍包含训练集内的缺失填补，方便理解完整流程。
''')
code('''
# 先检查标签和编号是否符合预期，再执行固定的清洗规则。
assert raw["EmployeeNumber"].is_unique, "员工编号存在重复，请检查数据。"
assert set(raw[TARGET].unique()) == {"Yes", "No"}
drop_columns = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]

cleaned = raw.drop(columns=drop_columns).copy()
cleaned.insert(0, ROW_ID, raw["EmployeeNumber"])
cleaned[TARGET] = cleaned[TARGET].map({"No": 0, "Yes": 1})
write_csv(cleaned, DATA / "cleaned.csv")
write_json({"删除字段": drop_columns, "标签映射": {"No": 0, "Yes": 1},
            "审计编号": ROW_ID, "模型输入数": cleaned.shape[1] - 2}, REPORTS / "02_cleaning_rules.json")
print(f"清洗后 {len(cleaned)} 行、{cleaned.shape[1]} 列，其中 30 列特征 + 标签 + 审计编号。")
display(cleaned.head())
''')

md('''
## 3. 固定训练集与测试集

按离职标签**分层划分**：70% 训练、30% 测试。先划分，再做 EDA、学习数据变换、采样和调参。后续所有模型使用同一份测试集，测试集保持原来的类别比例。
''')
code('''
# stratify 保持两部分离职比例接近；random_state 保证划分可复现。
train_clean, test_clean = train_test_split(
    cleaned, test_size=0.30, stratify=cleaned[TARGET], random_state=SEED)
train_clean = train_clean.reset_index(drop=True)
test_clean = test_clean.reset_index(drop=True)

# 这是防止数据泄漏的第一道检查：同一员工不能既用于训练，又用于测试。
train_ids, test_ids = set(train_clean[ROW_ID]), set(test_clean[ROW_ID])
assert train_ids.isdisjoint(test_ids)
assert train_ids | test_ids == set(cleaned[ROW_ID])
assert test_clean[ROW_ID].is_unique
X_train_raw, y_train = split_xy(train_clean)
X_test_raw, y_test = split_xy(test_clean)
write_csv(train_clean, DATA / "train_clean.csv")
write_csv(test_clean, DATA / "test_clean.csv")
split_counts = pd.concat([class_counts(train_clean, "训练集"), class_counts(test_clean, "测试集")], ignore_index=True)
write_csv(split_counts, TABLES / "03_split_counts.csv")
write_json({"seed": SEED, "overlap": 0, "train_ids": sorted(train_ids),
            "test_ids": sorted(test_ids)}, REPORTS / "03_split_audit.json")
display(split_counts)
''')

md('''
## 4. 探索性分析：只观察训练集

用直方图看各数值字段分布，用箱线图比较离职与未离职员工，用相关性热力图观察线性关联。图中的关联不代表因果关系；本例保留全部清洗后的特征，不按这些图筛掉字段。
''')
code('''
# 从训练数据识别数值和类别字段；不包含 Attrition 和 _row_id。
numeric_features = X_train_raw.select_dtypes(include="number").columns.tolist()
categorical_features = [name for name in X_train_raw if name not in numeric_features]
print("数值字段：", len(numeric_features), "；类别字段：", len(categorical_features))

# 每行 4 个小图，多余的坐标轴隐藏。
rows = math.ceil(len(numeric_features) / 4)
fig, axes = plt.subplots(rows, 4, figsize=(18, rows * 3))
for ax, name in zip(axes.flat, numeric_features):
    sns.histplot(data=train_clean, x=name, bins=20, ax=ax, color="#4776a8")
    ax.set_title(name)
    ax.set_xlabel("")
    ax.set_ylabel("人数")
for ax in list(axes.flat)[len(numeric_features):]:
    ax.set_visible(False)
fig.suptitle("数值字段分布（仅训练集）", fontsize=18)
fig.tight_layout(rect=[0, 0, 1, 0.97])
save_figure("04_numeric_distributions.png")
''')
code('''
# 按离职标签分组，比较同一字段在两组员工中的分布。
fig, axes = plt.subplots(rows, 4, figsize=(18, rows * 3))
for ax, name in zip(axes.flat, numeric_features):
    sns.boxplot(data=train_clean, x=TARGET, y=name, ax=ax, color="#8cb9d8", fliersize=2)
    ax.set_title(name)
    ax.set_xlabel("0 未离职 / 1 已离职")
    ax.set_ylabel("")
for ax in list(axes.flat)[len(numeric_features):]:
    ax.set_visible(False)
fig.suptitle("数值字段与离职情况（仅训练集）", fontsize=18)
fig.tight_layout(rect=[0, 0, 1, 0.97])
save_figure("04_attrition_boxplots.png")
''')
code('''
# 相关性只对数值列计算，避免把文本类别或编号误放进去。
corr = train_clean[numeric_features + [TARGET]].corr()
write_csv(corr.reset_index(), TABLES / "04_correlation_matrix.csv")
plt.figure(figsize=(16, 13))
sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
            annot=True, fmt=".2f", annot_kws={"size": 6})
plt.title("数值字段相关性（仅训练集）")
save_figure("04_correlation_heatmap.png")

# 按相关系数绝对值排序：正负关系都应该看，不能只挑正相关。
associations = corr[TARGET].drop(TARGET).rename("correlation").rename_axis("feature").reset_index()
associations["absolute_correlation"] = associations["correlation"].abs()
associations = associations.sort_values("absolute_correlation", ascending=False)
write_csv(associations, TABLES / "04_attrition_correlations.csv")
display(associations.head(10))
''')
code('''
# 对部门、加班等类别字段，统计每种取值的人数和离职比例。
category_tables = []
fig, axes = plt.subplots(4, 2, figsize=(15, 18))
for ax, name in zip(axes.flat, categorical_features):
    group = train_clean.groupby(name, observed=True)[TARGET].agg(["mean", "count"]).reset_index()
    category_tables.append(group.rename(columns={name: "category", "mean": "attrition_rate"}).assign(feature=name))
    sns.barplot(data=group, x="mean", y=name, ax=ax, color="#4776a8")
    ax.set_title(name)
    ax.set_xlabel("离职比例")
    ax.set_ylabel("")
    ax.set_xlim(0, max(0.5, group["mean"].max() + 0.05))
for ax in list(axes.flat)[len(categorical_features):]:
    ax.set_visible(False)
fig.tight_layout()
save_figure("04_categorical_attrition_rates.png")
write_csv(pd.concat(category_tables, ignore_index=True), TABLES / "04_categorical_attrition_rates.csv")
''')

md('''
## 5. 归一化和独热编码

数值字段：训练集内填补缺失值，然后 MinMax 缩放。类别字段：训练集内填补缺失值，然后 One-Hot 编码。

**训练集使用 `fit_transform`，测试集只能使用 `transform`。** 测试值超出训练范围时，缩放后可能小于 0 或大于 1，这是正常的，不用测试数据重新拟合。原文只提到可考虑 log1p，没有实际执行，本例也不额外增加该变换。
''')
code('''
def build_preprocessor():
    """每次返回一个全新的、尚未拟合的预处理器，供全训练集或交叉验证折使用。"""
    numeric_steps = SklearnPipeline([
        ("impute", SimpleImputer(strategy="median")),   # 缺失值用当前训练数据中位数填补
        ("scale", MinMaxScaler()),                     # 学习当前训练数据的最小值和最大值
    ])
    category_steps = SklearnPipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    # pandas 输出保留列名，后面画特征重要性图和核验列顺序会更清楚。
    return ColumnTransformer([
        ("numeric", numeric_steps, numeric_features),
        ("category", category_steps, categorical_features),
    ], verbose_feature_names_out=False).set_output(transform="pandas")

preprocessor = build_preprocessor()
X_train_encoded = preprocessor.fit_transform(X_train_raw)
X_test_encoded = preprocessor.transform(X_test_raw)
assert X_train_encoded.columns.tolist() == X_test_encoded.columns.tolist()
assert np.isfinite(X_train_encoded.to_numpy()).all()
assert np.isfinite(X_test_encoded.to_numpy()).all()

# 将标签和审计编号放回导出的表格，真正训练时仍会排除这两列。
def with_labels(features, original):
    frame = features.reset_index(drop=True).copy()
    frame.insert(0, TARGET, original[TARGET].to_numpy())
    frame.insert(0, ROW_ID, original[ROW_ID].to_numpy())
    return frame

train_encoded = with_labels(X_train_encoded, train_clean)
test_encoded = with_labels(X_test_encoded, test_clean)
write_csv(train_encoded, DATA / "train_encoded.csv")
write_csv(test_encoded, DATA / "test_encoded.csv")
joblib.dump(preprocessor, MODELS / "preprocessor.joblib")
write_json({"features": X_train_encoded.columns.tolist()}, REPORTS / "05_feature_names.json")
scaler = preprocessor.named_transformers_["numeric"].named_steps["scale"]
write_csv(pd.DataFrame({"feature": numeric_features, "training_min": scaler.data_min_,
                        "training_max": scaler.data_max_}), TABLES / "05_scaling_parameters.csv")
print(f"得到 {X_train_encoded.shape[1]} 个模型特征；加上标签和审计编号后，CSV 共 {train_encoded.shape[1]} 列。")
display(train_encoded.head())
''')

md('''
## 6. 训练集欠采样

保留全部离职员工，从未离职员工中随机抽取相同数量。测试集不改变。这里得到的采样结果用于**最终模型拟合**；调参时必须在每个训练折中重新采样。
''')
code('''
def make_sampler(kind):
    """返回对应采样器；passthrough 表示保留原始类别比例。"""
    if kind == "under":
        return RandomUnderSampler(random_state=SEED)
    if kind == "over":
        return RandomOverSampler(random_state=SEED)
    return "passthrough"

def resample_training(frame, kind):
    """采样时不使用员工编号，但通过 sample_indices_ 追踪每条记录来源。"""
    x, y = split_xy(frame)
    sampler = make_sampler(kind)
    resampled_x, resampled_y = sampler.fit_resample(x, y)
    result = resampled_x.reset_index(drop=True).copy()
    result.insert(0, TARGET, np.asarray(resampled_y))
    result.insert(0, ROW_ID, frame.iloc[sampler.sample_indices_][ROW_ID].to_numpy())
    assert set(result[ROW_ID]).issubset(train_ids)
    assert set(result[ROW_ID]).isdisjoint(test_ids)
    assert result[TARGET].value_counts().nunique() == 1
    write_csv(result, DATA / f"train_{kind}.csv")
    trace = result[[ROW_ID, TARGET]].copy()
    trace.insert(0, "sample_position", np.arange(len(trace)))
    write_csv(trace, TABLES / f"06_07_{kind}_sampling_trace.csv")
    return result

train_under = resample_training(train_encoded, "under")
assert train_under[ROW_ID].is_unique  # 欠采样是无放回抽样，不应出现同一员工多次。
under_counts = pd.concat([class_counts(train_encoded, "采样前"), class_counts(train_under, "欠采样后")])
display(under_counts)
plt.figure(figsize=(7, 4))
sns.barplot(data=under_counts, x="数据集", y="人数", hue=TARGET)
plt.title("训练集欠采样前后对比")
save_figure("06_undersampling.png")
''')

md('''
## 7. 训练集过采样

有放回地重复抽取离职员工记录，使两类数量一致。`RandomOverSampler` 复制已有记录，不是合成新的员工。复制记录不能在划分验证集之前完成，否则可能让同一员工的副本同时进入训练和验证。
''')
code('''
# 只对训练集过采样，测试集依然是原来的 441 名不同员工。
train_over = resample_training(train_encoded, "over")
over_counts = pd.concat([class_counts(train_encoded, "采样前"), class_counts(train_over, "过采样后")])
display(over_counts)
plt.figure(figsize=(7, 4))
sns.barplot(data=over_counts, x="数据集", y="人数", hue=TARGET)
plt.title("训练集过采样前后对比")
save_figure("07_oversampling.png")

# 使用字典统一管理三种训练方案，后面所有模型都比较这三组数据。
training_sets = {"original": train_encoded, "under": train_under, "over": train_over}
sampling_names = {"original": "原始比例", "under": "欠采样", "over": "过采样"}
sampling_counts = pd.concat([class_counts(frame, sampling_names[name]) for name, frame in training_sets.items()]
                           + [class_counts(test_encoded, "固定测试集")], ignore_index=True)
write_csv(sampling_counts, TABLES / "07_all_sampling_counts.csv")
display(sampling_counts)
''')

md('''
## 8. 准备统一的交叉验证和评价函数

这一节定义后面各模型会重复使用的代码。需要区分两个阶段：

1. **调参：**从尚未归一化和编码的 `X_train_raw` 出发，在每个训练折内拟合预处理、采样、模型；验证折保持原始比例。
2. **最终拟合：**使用第 5～7 节得到的处理结果和选好的参数，训练最终模型，在固定测试集上评价。

离职是正类。Accuracy 是所有人预测正确的比例；Precision 是预测离职者中真正离职的比例；Recall 是真正离职者中被识别出的比例；F1 综合 Precision 与 Recall。ROC-AUC 和 AP 使用预测概率，不依赖固定分类阈值；这里的 AP 指 average_precision，不是梯形积分形式的 PR-AUC。
''')
code('''
# 所有模型使用同样的五折划分，使验证结果更容易比较。
cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
fold_records = []
for fold, (fit_positions, validation_positions) in enumerate(cv.split(X_train_raw, y_train), start=1):
    fit_ids = set(train_clean.iloc[fit_positions][ROW_ID])
    validation_ids = set(train_clean.iloc[validation_positions][ROW_ID])
    assert fit_ids.isdisjoint(validation_ids)
    assert (fit_ids | validation_ids).isdisjoint(test_ids)
    for role, positions in [("train", fit_positions), ("validation", validation_positions)]:
        fold_records.extend({"fold": fold, ROW_ID: int(train_clean.iloc[pos][ROW_ID]), "role": role}
                            for pos in positions)
write_csv(pd.DataFrame(fold_records), TABLES / "08_cv_fold_assignments.csv")

# 多指标一起计算，但每个模型的参数选择标准延续原文。
scoring = {"accuracy": "accuracy", "precision": make_scorer(precision_score, zero_division=0),
           "recall": "recall", "f1": "f1", "roc_auc": "roc_auc", "average_precision": "average_precision"}

def calculate_metrics(y_true, y_pred, probability):
    """明确 labels=[0, 1]，避免把混淆矩阵的正负类解释颠倒。"""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, probability),
            "average_precision": average_precision_score(y_true, probability),
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

# 字典按 model_id 保存。重复执行一个模型单元格时覆盖该配置，不会生成重复行。
model_results = {}
prediction_results = {}
search_records = {}
trained_models = {}
''')
code('''
def tune_configuration(model_id, estimator, sampling, parameters, selection_metric, randomized=False):
    """只使用训练集交叉验证选择参数，不读取测试集成绩。"""
    # Pipeline 的执行顺序：当前训练折的预处理 → 采样 → 模型拟合。
    # 验证时只执行 transform 和 predict，采样器不会修改验证集。
    pipeline = SamplingPipeline([
        ("preprocess", build_preprocessor()),
        ("sample", make_sampler(sampling)),
        ("model", clone(estimator)),
    ])
    # 参数名前加 model__，表示设置 Pipeline 中 model 这一步的参数。
    parameter_space = {"model__" + name: values for name, values in parameters.items()}

    # liblinear 的底层随机状态不适合线程并发拟合，逻辑回归搜索固定串行。
    jobs = 1 if isinstance(estimator, LogisticRegression) else N_JOBS
    options = dict(estimator=pipeline, scoring=scoring, refit=False,
                   cv=cv, n_jobs=jobs, error_score="raise", return_train_score=False)
    if randomized:
        search = RandomizedSearchCV(param_distributions=parameter_space,
            n_iter=100 if SEARCH_MODE == "full" else 16, random_state=SEED, **options)
    else:
        # 空字典表示只有一个候选，用来评价默认参数或原文给定的固定参数。
        search = GridSearchCV(param_grid=parameter_space, **options)

    print(f"{model_id}：开始 {CV_FOLDS} 折交叉验证", flush=True)
    started = time.perf_counter()
    with parallel_backend("threading"), threadpool_limits(limits=1):
        search.fit(X_train_raw, y_train)
    elapsed = time.perf_counter() - started

    # 按指定的验证指标选择最佳候选；没有使用测试集进行选择。
    cv_results = pd.DataFrame(search.cv_results_)
    best_index = int(cv_results[f"mean_test_{selection_metric}"].idxmax())
    best_parameters = {name.removeprefix("model__"): value
                       for name, value in search.cv_results_["params"][best_index].items()}
    write_csv(cv_results, TABLES / f"{model_id}_cv_results.csv")
    cv_summary = {"cv_selection_metric": selection_metric,
        "cv_selection_score": cv_results.loc[best_index, f"mean_test_{selection_metric}"],
        "cv_average_precision": cv_results.loc[best_index, "mean_test_average_precision"],
        "cv_ap_std": cv_results.loc[best_index, "std_test_average_precision"],
        "cv_f1": cv_results.loc[best_index, "mean_test_f1"],
        "cv_recall": cv_results.loc[best_index, "mean_test_recall"],
        "cv_seconds": elapsed, "candidate_count": len(cv_results)}
    search_records[model_id] = {"model_id": model_id, "search_mode": SEARCH_MODE,
        "selection_metric": selection_metric, "search_space": parameters,
        "selected_parameters": clone(estimator).set_params(**best_parameters).get_params(),
        "candidate_count": len(cv_results), "fit_count": len(cv_results) * CV_FOLDS}
    return best_parameters, cv_summary
''')
code('''
def fit_evaluate_save(model_id, estimator, sampling, best_parameters, cv_summary):
    """用完整训练结果拟合选定参数，评估固定测试集，并保存模型和图表。"""
    frame = training_sets[sampling]
    fit_x, fit_y = split_xy(frame)
    assert set(frame[ROW_ID]).issubset(train_ids)
    assert set(frame[ROW_ID]).isdisjoint(test_ids)
    assert fit_x.columns.tolist() == X_test_encoded.columns.tolist()
    model = clone(estimator).set_params(**best_parameters)
    with threadpool_limits(limits=1):
        model.fit(fit_x, fit_y)

    # predict 使用模型默认分类规则；不在测试集上调节阈值。
    probability = model.predict_proba(X_test_encoded)[:, 1]
    prediction = model.predict(X_test_encoded)
    row = {"model_id": model_id, "sampling": sampling, "train_rows": len(frame),
        "unique_train_employees": frame[ROW_ID].nunique(), "test_rows": len(test_clean),
        "train_accuracy": accuracy_score(fit_y, model.predict(fit_x)), **cv_summary,
        **calculate_metrics(y_test, prediction, probability)}
    model_results[model_id] = row
    prediction_results[model_id] = pd.DataFrame({"model_id": model_id, ROW_ID: test_clean[ROW_ID],
        "y_true": y_test, "y_pred": prediction, "probability": probability})

    # 保存已拟合预处理器 + 已拟合模型。加载后可直接接受清洗后的 30 个原始特征。
    inference = SklearnPipeline([("preprocess", preprocessor), ("model", model)])
    model_path = MODELS / f"{model_id}.joblib"
    joblib.dump(inference, model_path, compress=3)
    loaded = joblib.load(model_path)
    np.testing.assert_allclose(loaded.predict_proba(X_test_raw)[:, 1], probability, rtol=1e-9, atol=1e-10)
    trained_models[model_id] = inference

    # 分类报告和混淆矩阵中，行是真实类别、列是预测类别。
    report = pd.DataFrame(classification_report(y_test, prediction, output_dict=True, zero_division=0))
    write_csv(report.T.reset_index(names="label"), TABLES / f"{model_id}_classification_report.csv")
    plt.figure(figsize=(5.5, 4.6))
    sns.heatmap(confusion_matrix(y_test, prediction, labels=[0, 1]), annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["未离职 0", "已离职 1"], yticklabels=["未离职 0", "已离职 1"])
    plt.xlabel("预测类别")
    plt.ylabel("真实类别")
    plt.title(f'{model_id}\\n召回率 {row["recall"]:.1%} / 精确率 {row["precision"]:.1%}')
    save_figure(f"{model_id}_confusion_matrix.png", show=SHOW_ALL_MODEL_FIGURES)

    # 逻辑回归保存带方向的系数，树模型保存不纯度重要性；二者都不是因果结论。
    importance = model.coef_[0] if hasattr(model, "coef_") else model.feature_importances_
    feature_table = pd.DataFrame({"feature": fit_x.columns, "importance": importance,
                                 "absolute_importance": np.abs(importance)}).sort_values("absolute_importance", ascending=False)
    write_csv(feature_table, TABLES / f"{model_id}_feature_importance.csv")
    top_features = feature_table.head(15).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top_features["feature"], top_features["importance"], color="#4776a8")
    plt.title(model_id + ("：逻辑回归系数" if hasattr(model, "coef_") else "：特征重要性"))
    plt.xlabel("系数（带方向）" if hasattr(model, "coef_") else "不纯度重要性")
    save_figure(f"{model_id}_feature_importance.png", show=SHOW_ALL_MODEL_FIGURES)

    # 每个模型完成后立即保存结果，即使后续计算被中断，也能查看已完成的部分。
    write_csv(pd.DataFrame(model_results.values()), TABLES / "all_metrics.csv")
    write_csv(pd.concat(prediction_results.values(), ignore_index=True), TABLES / "all_predictions.csv")
    write_json(list(search_records.values()), REPORTS / "search_config.json")
    print(f'{model_id} 完成：精确率={row["precision"]:.4f}，召回率={row["recall"]:.4f}，AP={row["average_precision"]:.4f}', flush=True)
    return row

def run_experiment(model_id, estimator, sampling, parameters, selection_metric, randomized=False):
    """将参数选择和最终拟合连接起来，后面的模型单元格只需写清差异。"""
    best_parameters, cv_summary = tune_configuration(
        model_id, estimator, sampling, parameters, selection_metric, randomized)
    return fit_evaluate_save(model_id, estimator, sampling, best_parameters, cv_summary)

def show_family(prefix):
    """显示刚刚运行的一组模型，便于边学习边比较。"""
    frame = pd.DataFrame([row for key, row in model_results.items() if key.startswith(prefix)])
    display(frame[["model_id", "cv_average_precision", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]])
''')

md('''
## 9. 逻辑回归：原始比例、欠采样、过采样

使用 L1 正则化和 liblinear 求解器。`C` 越小，正则化越强。按照原文，以训练集交叉验证的**召回率**选择 `C`。
''')
code('''
# 三种数据方案分别调参，候选 C 与原文一致。
logistic = LogisticRegression(penalty="l1", solver="liblinear", max_iter=3000, random_state=SEED, n_jobs=1)
logistic_parameters = {"C": [0.01, 0.1, 1, 10, 100]}
for sampling in training_sets:
    run_experiment(f"08_tuned_{sampling}", logistic, sampling, logistic_parameters, selection_metric="recall")
show_family("08_")
''')

md('''
## 10. 决策树：默认参数与网格搜索

先比较三种数据方案的默认模型，再按**准确率**选择参数。`max_depth` 控制树深，`min_samples_leaf` 控制叶节点最少样本数；它们会影响模型复杂度和过拟合程度。
''')
code('''
# 默认参数作为基线：不额外搜索，但仍计算相同五折验证指标。
tree = DecisionTreeClassifier(random_state=SEED)
for sampling in training_sets:
    run_experiment(f"09_default_{sampling}", tree, sampling, {}, selection_metric="accuracy")
show_family("09_default")
''')
code('''
# standard 共 64 组候选；full 使用原文 4332 组候选。
tree_parameters = {
    "criterion": ["gini", "entropy"],             # 节点分裂的不纯度衡量方法
    "splitter": ["best", "random"],              # 选择最佳切分，或加入随机切分
    "max_depth": list(range(1, 20)) if SEARCH_MODE == "full" else [3, 5, 7, None],
    "min_samples_split": [2, 3, 4] if SEARCH_MODE == "full" else [2, 5],
    "min_samples_leaf": list(range(1, 20)) if SEARCH_MODE == "full" else [1, 4],
}
for sampling in training_sets:
    run_experiment(f"09_grid_{sampling}", tree, sampling, tree_parameters, selection_metric="accuracy")
show_family("09_")
''')

md('''
## 11. 随机森林：默认参数

随机森林让多棵树共同判断。这里固定随机种子，树数为默认的 100；搜索并行已经由外层控制，所以单个森林的 `n_jobs=1`，避免嵌套并行。
''')
code('''
# 先训练三种采样方案的默认随机森林，作为后续调参的对照。
forest = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)
for sampling in training_sets:
    run_experiment(f"10_default_{sampling}", forest, sampling, {}, selection_metric="f1")
show_family("10_")
''')

md('''
## 12. 随机森林：网格搜索

按照原文，以交叉验证 **F1** 选择参数。standard 每种采样方案 8 个候选。full 保留原文的不同参数组合；原文 `auto` 与 `sqrt` 对随机森林分类器含义相同，本例统一为 `sqrt` 并去重，得到 384 个不同组合。
''')
code('''
# 网格搜索遍历下列参数列表的所有组合。
forest_grid_parameters = {
    "n_estimators": [100, 500, 1000, 1500] if SEARCH_MODE == "full" else [100, 300],  # 树的数量
    "max_features": ["sqrt"],                   # 每次分裂只考虑部分特征
    "max_depth": [2, 3, 5, None] if SEARCH_MODE == "full" else [7, None],
    "min_samples_split": [2, 5, 10] if SEARCH_MODE == "full" else [2],
    "min_samples_leaf": [1, 2, 4, 10] if SEARCH_MODE == "full" else [1, 4],
    "bootstrap": [True, False] if SEARCH_MODE == "full" else [True],
}
for sampling in training_sets:
    run_experiment(f"11_grid_{sampling}", forest, sampling, forest_grid_parameters, selection_metric="f1")
show_family("11_grid")
''')
code('''
# 额外复跑原文给出的“网格搜索最佳参数”，数据流程仍使用修正后的划分。
# 这是固定参数验证，不声称本次 standard 搜索重新找到了这组参数。
article_grid_parameters = {"n_estimators": 1500, "min_samples_leaf": 2, "min_samples_split": 5,
    "max_features": "sqrt", "max_depth": None, "bootstrap": True}
article_grid_forest = clone(forest).set_params(**article_grid_parameters)
run_experiment("11_article_params_under", article_grid_forest, "under", {}, selection_metric="f1")
show_family("11_")
''')

md('''
## 13. 随机森林：随机搜索

随机搜索从候选空间中抽取部分参数组合。standard 抽取 16 次，full 与原文一样抽取 100 次。仍按 F1 选择参数。
''')
code('''
# 较大的参数空间不必全部遍历，通过固定种子的随机抽样选择候选组合。
forest_random_parameters = {
    "n_estimators": [100, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]
                    if SEARCH_MODE == "full" else [100, 200, 400, 800],
    "max_features": ["sqrt"],
    "max_depth": list(range(10, 111, 10)) + [None] if SEARCH_MODE == "full" else [5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "bootstrap": [True, False],
}
for sampling in training_sets:
    run_experiment(f"12_random_{sampling}", forest, sampling, forest_random_parameters,
                   selection_metric="f1", randomized=True)
show_family("12_random")
''')
code('''
# 额外验证原文给出的 1800 棵树的参数配置。
article_random_parameters = {"n_estimators": 1800, "min_samples_leaf": 2, "min_samples_split": 2,
    "max_features": "sqrt", "max_depth": 110, "bootstrap": True}
article_random_forest = clone(forest).set_params(**article_random_parameters)
run_experiment("12_article_params_under", article_random_forest, "under", {}, selection_metric="f1")
show_family("12_")
''')

md('''
## 14. 汇总、核验并选择候选模型

各模型按原文指标挑过参数后，使用统一的训练交叉验证 AP 比较候选配置。**不根据测试集分数选参数、阈值或模型。** 交叉验证也参与了模型选择，因此其分数可能偏乐观；固定测试集用于最后独立检查。一次划分不能证明某个算法对所有数据都更好。
''')
code('''
# 3 个逻辑回归 + 6 个决策树 + 3 个默认森林 + 3 个网格森林 + 3 个随机森林 + 2 个原文参数。
assert len(model_results) == 20, "模型尚未全部完成，请从上到下运行所有训练单元格。"
comparison = pd.DataFrame(model_results.values()).sort_values(
    ["cv_average_precision", "model_id"], ascending=[False, True]).reset_index(drop=True)
predictions = pd.concat(prediction_results.values(), ignore_index=True)
assert len(predictions) == 20 * len(test_clean)

# 从逐人预测重新计算指标，确认结果表没有错位、漏行或错用测试标签。
verification_rows = []
for row in comparison.itertuples(index=False):
    part = prediction_results[row.model_id]
    assert part[ROW_ID].is_unique
    assert part[ROW_ID].tolist() == test_clean[ROW_ID].tolist()
    np.testing.assert_array_equal(part.y_true, y_test)
    assert np.isfinite(part.probability).all() and part.probability.between(0, 1).all()
    recalculated = calculate_metrics(part.y_true, part.y_pred, part.probability)
    for name, value in recalculated.items():
        np.testing.assert_allclose(value, getattr(row, name), atol=1e-10)
    verification_rows.append({"model_id": row.model_id, "predictions": len(part), "status": "passed"})
write_csv(pd.DataFrame(verification_rows), TABLES / "14_verification_results.csv")
write_csv(comparison, TABLES / "model_comparison.csv")
write_csv(predictions, TABLES / "all_predictions.csv")

# 最大训练交叉验证 AP 对应的配置作为候选；并列时按 model_id 排序。
selected = comparison.iloc[0]
selected_id = selected["model_id"]
write_json({"model_id": selected_id, "selection_rule": "最高训练集五折平均 AP",
    "test_used_for_selection": False, "cv_average_precision": selected.cv_average_precision,
    "cv_ap_std": selected.cv_ap_std}, REPORTS / "selected_model.json")
columns_to_show = ["model_id", "cv_average_precision", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]
display(comparison[columns_to_show].round(4))
print("按训练交叉验证选择的候选：", selected_id)
''')

md('''
### 与“全部预测不离职”的基准比较

多数类占比很高时，仅看准确率可能产生误解。下面的基准根本没有识别任何离职员工，却仍然能获得较高准确率。
''')
code('''
# 基准概率使用训练集离职比例，预测类别始终为 0。
baseline_metrics = calculate_metrics(y_test, np.zeros(len(y_test), dtype=int),
    np.full(len(y_test), y_train.mean()))
baseline_frame = pd.DataFrame([{"model_id": "全部预测未离职", **baseline_metrics}])
write_csv(baseline_frame, TABLES / "14_majority_baseline.csv")
display(baseline_frame[["model_id", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]])
''')

md('''
## 15. ROC、PR 曲线与指标比较

图中展示按训练交叉验证 AP 选出的前六个配置。ROC 越靠左上方通常越好；PR 图同时显示识别更多离职员工时精确率如何变化。图例中的 AP 通过 `average_precision_score` 计算。
''')
code('''
# 使用同一份固定测试集的概率，绘制两种评价曲线。
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
for row in comparison.head(6).itertuples(index=False):
    part = prediction_results[row.model_id]
    fpr, tpr, _ = roc_curve(part.y_true, part.probability)
    precision, recall, _ = precision_recall_curve(part.y_true, part.probability)
    axes[0].plot(fpr, tpr, label=f"{row.model_id} ({row.roc_auc:.3f})")
    axes[1].plot(recall, precision, label=f"{row.model_id} ({row.average_precision:.3f})")
axes[0].plot([0, 1], [0, 1], "--", color="gray", label="随机排序")
axes[1].axhline(y_test.mean(), linestyle="--", color="gray", label=f"基准 {y_test.mean():.3f}")
axes[0].set(xlabel="假阳性率 FPR", ylabel="真正率 TPR / 召回率", title="ROC 曲线（图例为 ROC-AUC）")
axes[1].set(xlabel="召回率 Recall", ylabel="精确率 Precision", title="PR 曲线（图例为 AP）")
for ax in axes:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
fig.suptitle("按训练交叉验证 AP 选出的前六个配置：固定测试集表现", fontsize=15)
fig.tight_layout()
save_figure("15_roc_and_pr_curves.png")
''')
code('''
# 展示候选模型之间的精确率、召回率、F1、ROC-AUC 和 AP，避免只看某一列。
top_models = comparison.head(8).set_index("model_id")[["precision", "recall", "f1", "roc_auc", "average_precision"]]
ax = top_models.plot.barh(figsize=(12, 8), width=0.8)
ax.invert_yaxis()
ax.set_xlim(0, 1.03)
ax.set_xlabel("测试集指标")
ax.set_ylabel("")
ax.set_title("训练交叉验证 AP 前八个配置的测试表现")
ax.legend(loc="lower right", fontsize=8)
save_figure("15_metric_comparison.png")
''')

md('''
## 16. 查看候选模型、重新加载并预测

展示候选模型的混淆矩阵与特征权重，再演示如何加载保存的模型。这里使用已有测试员工演示预测，并非又加入了一个新测试集。模型接收清洗后的 30 个原始字段，不接收标签和员工编号。
''')
code('''
# 即使前面没有展开全部模型图片，这里仍展示选中模型的两张图。
display(Markdown(f"**候选模型：{selected_id}**"))
display(Image(filename=str(PLOTS / f"{selected_id}_confusion_matrix.png"), width=650))
display(Image(filename=str(PLOTS / f"{selected_id}_feature_importance.png"), width=800))

# 把候选模型另存为固定文件名，后续使用时不必先查模型编号。
joblib.dump(trained_models[selected_id], MODELS / "selected_model.joblib", compress=3)
reloaded_model = joblib.load(MODELS / "selected_model.joblib")
example_x = X_test_raw.head(5).copy()
example_result = pd.DataFrame({ROW_ID: test_clean[ROW_ID].head(5), "实际标签": y_test.head(5),
    "预测标签": reloaded_model.predict(example_x),
    "离职预测概率": reloaded_model.predict_proba(example_x)[:, 1]})
write_csv(example_result, TABLES / "16_prediction_example.csv")
display(example_result)
''')

md('''
## 17. 保存实验说明和最终验证

Notebook 已包含所有运行结果；此外保存一个简短 Markdown 报告和机器可读验证记录，便于不打开 Notebook 时快速查看结论。
''')
code('''
# 检查原始数据未被修改，模型数量和每份预测的测试员工数量完整。
assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == raw_hash
assert len(trained_models) == 20
assert all(len(part) == len(test_clean) for part in prediction_results.values())
summary = {
    "search_mode": SEARCH_MODE, "seed": SEED, "python": platform.python_version(), "packages": versions,
    "raw_csv_sha256": raw_hash, "raw_rows": len(raw), "raw_columns": raw.shape[1],
    "training_rows": len(train_clean), "test_rows": len(test_clean),
    "under_rows": len(train_under), "over_rows": len(train_over),
    "feature_count": X_train_encoded.shape[1], "model_count": len(model_results),
    "prediction_rows": len(predictions), "train_test_employee_overlap": 0,
    "cross_validation_fit_count": sum(item["fit_count"] for item in search_records.values()),
    "selected_model": selected_id, "metric_recalculation": "passed", "saved_model_reload": "passed",
    "png_count": len(list(PLOTS.glob("*.png"))), "raw_csv_unchanged": True,
}
write_json(summary, REPORTS / "run_summary.json")

# 报告明确区分准确率和精确率，并说明当前单次划分的局限。
report_text = f"""# Notebook 完整复现结果

搜索模式：{SEARCH_MODE}。共完成 {len(model_results)} 个模型配置，使用同一份 {len(test_clean)} 人测试集，其中离职 {int(y_test.sum())} 人。

按训练集五折平均 AP 选择的候选是 **{selected_id}**，验证 AP 为 {selected.cv_average_precision:.4f}。

测试表现：准确率 {selected.accuracy:.2%}，精确率 {selected.precision:.2%}，召回率 {selected.recall:.2%}，F1 {selected.f1:.4f}，ROC-AUC {selected.roc_auc:.4f}，AP {selected.average_precision:.4f}。

实际离职的 {int(y_test.sum())} 人中识别出 {int(selected.tp)} 人，漏掉 {int(selected.fn)} 人；另有 {int(selected.fp)} 名未离职员工被误报。

{markdown_table(comparison[columns_to_show])}

全部预测未离职的基准准确率为 {baseline_metrics['accuracy']:.2%}，召回率为 0%，因此不能只看准确率。

所有代码都在 Notebook 中；数据源仅为同文件夹 raw.csv。原始输入未改动，训练测试员工零重叠，预处理及采样在每个交叉验证训练折内重新执行。

standard 是完整流程的较小搜索范围，并额外验证原文两组森林参数；full 可扩大搜索。本次不以原文的高分作为目标，因为原文存在数据重叠和指标混用。

一次固定划分的分数不足以证明某个算法总是最优。交叉验证参与了配置选择，可能偏乐观；测试数据用于独立检查。数据没有未来预测时间窗口，因此这里验证的是历史标签分类。

完整代码、注释、图像和执行输出见员工离职预测_完整复现.ipynb；全部指标见 outputs/tables/model_comparison.csv，候选模型见 outputs/models/selected_model.joblib。
"""
(REPORTS / "结果说明.md").write_text(report_text, encoding="utf-8")
display(Markdown(report_text))
print("全部操作完成，结果已保存到：", OUTPUT)
''')

md('''
## 参考与许可说明

参考用户提供的 CSDN 博主 **jo~jo** 的三篇案例文章。原文声明采用 CC BY-SA 4.0；本改写保留出处，说明与案例代码按相同许可提供，数据仍遵循其来源条款。

- [第一篇：数据处理](https://blog.csdn.net/weixin_45335059/article/details/115860016)
- [第二篇：模型训练](https://blog.csdn.net/weixin_45335059/article/details/115868482)
- [第三篇：模型评估](https://blog.csdn.net/weixin_45335059/article/details/115913287)
- [原文提供的 Kaggle 数据页面](https://www.kaggle.com/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- [scikit-learn：预处理与数据泄漏](https://scikit-learn.org/stable/common_pitfalls.html)
- [imbalanced-learn：采样与数据泄漏](https://imbalanced-learn.org/stable/common_pitfalls.html)

数据的业务含义与限制应结合来源理解。分类概率和特征权重不表示离职原因已经得到因果验证。
''')

# Notebook 中保存的是上面所有函数的完整源码，不引用本生成脚本。
notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
nbf.validate(notebook)
destination = ROOT / "员工离职预测_完整复现.ipynb"
nbf.write(notebook, destination)
print(f"已生成 {destination.name}：{len(cells)} 个单元格，其中 {sum(c.cell_type == 'code' for c in cells)} 个代码单元格。")

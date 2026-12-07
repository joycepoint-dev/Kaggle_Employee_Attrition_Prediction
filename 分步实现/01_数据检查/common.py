"""复制到每个操作目录的公共函数；只读取当前操作目录内的项目文件。"""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform

# 在导入绘图库之前固定缓存目录，避免图片/缓存写到项目根目录。
BASE = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(BASE / '.mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

SEED = 42
TARGET = 'Attrition'
ROW_ID = '_row_id'
DROP = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
SAMPLING_LABELS = {'original': '原始比例', 'under': '欠采样', 'over': '过采样'}

sns.set_theme(style='whitegrid', palette='deep')
fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams['font.sans-serif'] = [x for x in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans'] if x in fonts]
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def markdown_table(frame):
    """不依赖 tabulate 的简洁 Markdown 表格。"""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f'{v:.4f}'
        return str(v).replace('|', '/')
    rows = ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
            '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    rows.extend('| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in frame.itertuples(index=False, name=None))
    return '\n'.join(rows)


class LocalRun:
    def __init__(self, script):
        self.base = Path(script).resolve().parent
        self.inputs = {}

    def path(self, name):
        path = (self.base / name).resolve()
        if not path.is_relative_to(self.base):
            raise ValueError(f'禁止跨操作目录访问文件: {name}')
        return path

    def input(self, name):
        path = self.path(name)
        if not path.is_file():
            raise FileNotFoundError(f'缺少本步骤的输入副本: {path}。请先运行总入口准备数据。')
        self.inputs[name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'bytes': path.stat().st_size}
        return path

    def read(self, name):
        data = pd.read_csv(self.input(name))
        self.inputs[name].update(rows=len(data), columns=len(data.columns))
        return data

    def output(self, name):
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def csv(self, frame, name):
        frame.to_csv(self.output(name), index=False, encoding='utf-8-sig')

    def json(self, data, name):
        self.output(name).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=json_default), encoding='utf-8')

    def figure(self, name):
        plt.savefig(self.output('plots/' + name), bbox_inches='tight', dpi=160)
        plt.close()

    def finish(self, title, body):
        versions = {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'imbalanced-learn', 'matplotlib', 'seaborn', 'joblib', 'scipy']}
        self.json({'step': self.base.name, 'seed': SEED, 'python': platform.python_version(), 'packages': versions, 'inputs': self.inputs}, 'run_manifest.json')
        inputs = '\n'.join(f'- `{name}`' for name in self.inputs)
        text = f'# {title}\n\n{body}\n\n## 本次实际读取的输入副本\n\n{inputs}\n\n输入文件的行数和 SHA-256 校验值见 `run_manifest.json`。所有项目数据均从本操作目录读取。\n'
        self.output('结果说明.md').write_text(text, encoding='utf-8')
        print(f'完成: {self.base.name}', flush=True)


def xy(frame):
    return frame.drop(columns=[TARGET, ROW_ID]), frame[TARGET].astype(int)


def preprocessor_for(x):
    numeric = x.select_dtypes(include='number').columns.tolist()
    category = [c for c in x.columns if c not in numeric]
    # 填补规则也只从训练集学习；当前 CSV 没有缺失值。
    numeric_pipe = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', MinMaxScaler())])
    category_pipe = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                              ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    return ColumnTransformer([('numeric', numeric_pipe, numeric), ('category', category_pipe, category)],
                             verbose_feature_names_out=False).set_output(transform='pandas')


def sampler_for(kind):
    if kind == 'under':
        return RandomUnderSampler(random_state=SEED)
    if kind == 'over':
        return RandomOverSampler(random_state=SEED)
    return 'passthrough'


def class_counts(frame, name):
    counts = frame[TARGET].value_counts().sort_index()
    return pd.DataFrame({'dataset': name, TARGET: counts.index, 'count': counts.values, 'ratio': counts.values / len(frame)})


def assert_disjoint(train, test):
    if not test[ROW_ID].is_unique:
        raise AssertionError('测试集出现重复员工')
    if set(train[ROW_ID]) & set(test[ROW_ID]):
        raise AssertionError('训练与测试员工重叠')
    if not set(train[TARGET]).issubset({0, 1}) or set(test[TARGET]) != {0, 1}:
        raise AssertionError('标签必须为 0/1 且测试集含两类')


def run_sampling(script, kind):
    run = LocalRun(script)
    train = run.read('train_encoded.csv')
    test = run.read('test_encoded.csv')
    assert_disjoint(train, test)
    x, y = xy(train)
    sampler = sampler_for(kind)
    sampled_x, sampled_y = sampler.fit_resample(x, y)
    result = sampled_x.reset_index(drop=True).copy()
    result.insert(0, TARGET, np.asarray(sampled_y))
    result.insert(0, ROW_ID, train.iloc[sampler.sample_indices_][ROW_ID].to_numpy())
    assert_disjoint(result, test)
    assert result[TARGET].value_counts().nunique() == 1
    assert set(result[ROW_ID]).issubset(set(train[ROW_ID]))
    if kind == 'under':
        assert result[ROW_ID].is_unique
    run.csv(result, f'train_{kind}.csv')
    trace = result[[ROW_ID, TARGET]].copy()
    trace.insert(0, 'sample_position', np.arange(len(trace)))
    run.csv(trace, 'tables/sampling_trace.csv')
    counts = pd.concat([class_counts(train, '采样前训练集'), class_counts(result, '采样后训练集'), class_counts(test, '未改变的测试集')])
    run.csv(counts, 'tables/class_counts.csv')
    sns.barplot(data=counts, x='dataset', y='count', hue=TARGET)
    plt.title(SAMPLING_LABELS[kind] + '前后类别数量')
    plt.xlabel(''); plt.ylabel('员工记录数')
    run.figure('sampling_comparison.png')
    detail = '随机删去部分未离职员工记录，保留全部离职员工。' if kind == 'under' else '有放回地重复抽取离职员工记录，不合成新员工。'
    run.finish(SAMPLING_LABELS[kind], f'{detail}\n\n训练记录数从 {len(train)} 变为 {len(result)}；不同员工数为 {result[ROW_ID].nunique()}。测试集保持 {len(test)} 人。\n\n{markdown_table(counts)}\n\n`_row_id` 只用于追踪员工身份，不进入模型。这里导出的采样数据用于最终模型拟合；调参时仍需在每个交叉验证训练折内重新采样。')

"""独立训练 XGBoost 主模型；只读取当前文件夹中的三个输入文件。"""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
import time

# 所有路径均以当前脚本所在文件夹为准，不读取原有分步骤项目或 Notebook。
BASE = Path(__file__).resolve().parent
OUTPUT = BASE / 'outputs'
DATA = OUTPUT / 'data'
TABLES = OUTPUT / 'tables'
PLOTS = OUTPUT / 'plots'
MODELS = OUTPUT / 'models'
REPORTS = OUTPUT / 'reports'
for folder in [DATA, TABLES, PLOTS, MODELS, REPORTS]:
    folder.mkdir(parents=True, exist_ok=True)
# 绘图库字体缓存属于临时运行文件，放入系统临时目录，避免污染项目文件夹。
MPL_CACHE = Path(tempfile.gettempdir()) / 'employee_attrition_xgboost_mpl'
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(MPL_CACHE)
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import parallel_backend
from threadpoolctl import threadpool_limits
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as SamplingPipeline
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier

SEED = 42
TARGET = 'Attrition'
ROW_ID = '_row_id'
CV_FOLDS = 5
SAMPLING_NAMES = {'original': '原始比例', 'under': '欠采样', 'over': '过采样'}

sns.set_theme(style='whitegrid', palette='deep')
fonts = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams['font.sans-serif'] = [name for name in
    ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans'] if name in fonts]
plt.rcParams['axes.unicode_minus'] = False


def write_csv(frame, path):
    """统一用带 BOM 的 UTF-8，便于在 Excel 中查看中文。"""
    frame.to_csv(path, index=False, encoding='utf-8-sig')


def write_json(value, path):
    """保存参数、版本和验证结果。"""
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert), encoding='utf-8')


def split_xy(frame):
    """员工编号和标签只用于审计，不能作为预测特征。"""
    return frame.drop(columns=[TARGET, ROW_ID]), frame[TARGET].astype(int)


def metrics(y_true, prediction, probability):
    """以离职类别1为正类，返回模型比较需要的全部指标。"""
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {'accuracy': accuracy_score(y_true, prediction),
            'precision': precision_score(y_true, prediction, zero_division=0),
            'recall': recall_score(y_true, prediction), 'f1': f1_score(y_true, prediction),
            'roc_auc': roc_auc_score(y_true, probability),
            'average_precision': average_precision_score(y_true, probability),
            'balanced_accuracy': balanced_accuracy_score(y_true, prediction),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def make_preprocessor(numeric, categorical):
    """每次返回未拟合的变换器，确保每个交叉验证训练折单独学习参数。"""
    numeric_pipe = SklearnPipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale', MinMaxScaler()),
    ])
    category_pipe = SklearnPipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([
        ('numeric', numeric_pipe, numeric),
        ('category', category_pipe, categorical),
    ], verbose_feature_names_out=False).set_output(transform='pandas')


def make_sampler(kind):
    """原始比例不采样；另外两种采样只会在训练数据内发生。"""
    if kind == 'under':
        return RandomUnderSampler(random_state=SEED)
    if kind == 'over':
        return RandomOverSampler(random_state=SEED)
    return 'passthrough'


def resample_encoded(frame, kind):
    """生成最终拟合使用的数据，同时保留每条记录对应的训练员工编号。"""
    if kind == 'original':
        return frame.copy()
    x, y = split_xy(frame)
    sampler = make_sampler(kind)
    sampled_x, sampled_y = sampler.fit_resample(x, y)
    result = sampled_x.reset_index(drop=True).copy()
    result.insert(0, TARGET, np.asarray(sampled_y))
    result.insert(0, ROW_ID, frame.iloc[sampler.sample_indices_][ROW_ID].to_numpy())
    return result


def parameter_space(search_mode):
    """standard 适合日常复跑；full 扩大候选范围和随机抽样次数。"""
    return {
        'model__n_estimators': [100, 200, 400, 600] if search_mode == 'full' else [100, 200, 400],
        'model__max_depth': [2, 3, 5, 7] if search_mode == 'full' else [2, 3, 5],
        'model__learning_rate': [0.01, 0.03, 0.05, 0.1, 0.2] if search_mode == 'full' else [0.03, 0.05, 0.1],
        'model__subsample': [0.7, 0.8, 1.0],
        'model__colsample_bytree': [0.7, 0.8, 1.0],
        'model__min_child_weight': [1, 3, 5, 10] if search_mode == 'full' else [1, 5],
        'model__gamma': [0, 0.05, 0.1, 0.3] if search_mode == 'full' else [0, 0.1],
        'model__reg_lambda': [0.5, 1, 2, 5] if search_mode == 'full' else [1, 5],
    }


def markdown_table(frame):
    """不依赖额外库生成简洁的 Markdown 表格。"""
    def fmt(value):
        return f'{value:.4f}' if isinstance(value, (float, np.floating)) else str(value).replace('|', '/')
    rows = ['| ' + ' | '.join(frame.columns) + ' |', '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    rows += ['| ' + ' | '.join(fmt(value) for value in row) + ' |'
             for row in frame.itertuples(index=False, name=None)]
    return '\n'.join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--search', choices=['standard', 'full'], default='standard')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs 必须至少为1')

    # 三个输入都是当前目录的独立副本，不访问原有实现目录。
    raw_path = BASE / 'raw.csv'
    baseline_path = BASE / 'baseline_results.csv'
    baseline_predictions_path = BASE / 'baseline_predictions.csv'
    missing_inputs = [
        path.name for path in (raw_path, baseline_path, baseline_predictions_path)
        if not path.is_file()
    ]
    if missing_inputs:
        raise FileNotFoundError(f'当前目录缺少输入文件：{missing_inputs}')
    raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    raw = pd.read_csv(raw_path)
    baseline = pd.read_csv(baseline_path)
    assert len(raw) == 1470 and raw.shape[1] == 35
    assert set(raw[TARGET]) == {'Yes', 'No'}
    assert raw.EmployeeNumber.is_unique

    # 使用和原有实现相同的清洗规则及随机划分，保证比较公平。
    cleaned = raw.drop(columns=['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']).copy()
    cleaned.insert(0, ROW_ID, raw.EmployeeNumber)
    cleaned[TARGET] = cleaned[TARGET].map({'No': 0, 'Yes': 1})
    train, test = train_test_split(cleaned, test_size=0.30, stratify=cleaned[TARGET], random_state=SEED)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    train_ids, test_ids = set(train[ROW_ID]), set(test[ROW_ID])
    assert train_ids.isdisjoint(test_ids)
    train_x_raw, train_y = split_xy(train)
    test_x_raw, test_y = split_xy(test)
    numeric = train_x_raw.select_dtypes(include='number').columns.tolist()
    categorical = [column for column in train_x_raw if column not in numeric]

    # 为最终模型拟合一次完整训练集预处理器；交叉验证另用全新的折内预处理器。
    preprocessor = make_preprocessor(numeric, categorical)
    train_x_encoded = preprocessor.fit_transform(train_x_raw)
    test_x_encoded = preprocessor.transform(test_x_raw)
    train_encoded = train_x_encoded.reset_index(drop=True).copy()
    train_encoded.insert(0, TARGET, train[TARGET].to_numpy())
    train_encoded.insert(0, ROW_ID, train[ROW_ID].to_numpy())
    test_encoded = test_x_encoded.reset_index(drop=True).copy()
    test_encoded.insert(0, TARGET, test[TARGET].to_numpy())
    test_encoded.insert(0, ROW_ID, test[ROW_ID].to_numpy())
    training_sets = {kind: resample_encoded(train_encoded, kind) for kind in SAMPLING_NAMES}
    for kind, frame in training_sets.items():
        assert set(frame[ROW_ID]).issubset(train_ids)
        assert set(frame[ROW_ID]).isdisjoint(test_ids)
        write_csv(frame, DATA / f'train_{kind}.csv')
    write_csv(test_encoded, DATA / 'test_encoded.csv')
    joblib.dump(preprocessor, MODELS / 'preprocessor.joblib')

    # 五折划分和原有对比模型完全一致；XGBoost 用训练折平均 AP 选参数。
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    xgb = XGBClassifier(objective='binary:logistic', eval_metric='logloss', tree_method='hist',
                        random_state=SEED, n_jobs=1)
    scoring = {'accuracy': 'accuracy', 'precision': 'precision', 'recall': 'recall', 'f1': 'f1',
               'roc_auc': 'roc_auc', 'average_precision': 'average_precision'}
    model_rows, prediction_frames, searches = [], [], []

    for kind, final_train in training_sets.items():
        model_id = f'xgboost_random_{kind}'
        pipeline = SamplingPipeline([
            ('preprocess', make_preprocessor(numeric, categorical)),
            ('sample', make_sampler(kind)),
            ('model', clone(xgb)),
        ])
        search = RandomizedSearchCV(pipeline, param_distributions=parameter_space(args.search),
            n_iter=100 if args.search == 'full' else 20, scoring=scoring, refit=False,
            cv=cv, random_state=SEED, n_jobs=args.jobs, error_score='raise')
        print(f'{model_id}: 开始五折随机搜索', flush=True)
        started = time.perf_counter()
        with parallel_backend('threading'), threadpool_limits(limits=1):
            search.fit(train_x_raw, train_y)
        elapsed = time.perf_counter() - started
        cv_results = pd.DataFrame(search.cv_results_)
        best_index = int(cv_results.mean_test_average_precision.idxmax())
        selected = {name.removeprefix('model__'): value
                    for name, value in search.cv_results_['params'][best_index].items()}
        write_csv(cv_results, TABLES / f'{model_id}_cv_results.csv')

        # 参数选定后，使用当前目录中已经生成的对应采样训练集拟合最终模型。
        fit_x, fit_y = split_xy(final_train)
        model = clone(xgb).set_params(**selected)
        with threadpool_limits(limits=1):
            model.fit(fit_x, fit_y)
        probability = model.predict_proba(test_x_encoded)[:, 1]
        prediction = model.predict(test_x_encoded)
        result = {'model_id': model_id, 'family': 'xgboost', 'variant': 'random', 'sampling': kind,
                  'train_rows': len(final_train), 'unique_train_employees': final_train[ROW_ID].nunique(),
                  'test_rows': len(test), 'cv_folds': CV_FOLDS, 'search_scope': args.search,
                  'cv_selection_metric': 'average_precision',
                  'cv_selection_score': cv_results.loc[best_index, 'mean_test_average_precision'],
                  'cv_average_precision': cv_results.loc[best_index, 'mean_test_average_precision'],
                  'cv_ap_std': cv_results.loc[best_index, 'std_test_average_precision'],
                  'cv_f1': cv_results.loc[best_index, 'mean_test_f1'],
                  'cv_recall': cv_results.loc[best_index, 'mean_test_recall'],
                  'cv_seconds': elapsed, 'train_accuracy': accuracy_score(fit_y, model.predict(fit_x)),
                  **metrics(test_y, prediction, probability)}
        model_rows.append(result)
        prediction_frames.append(pd.DataFrame({'model_id': model_id, ROW_ID: test[ROW_ID],
            'y_true': test_y, 'y_pred': prediction, 'probability': probability}))
        searches.append({'model_id': model_id, 'candidate_count': len(cv_results),
                         'fit_count': len(cv_results) * CV_FOLDS, 'selected_parameters': selected})

        # 保存可直接接收清洗后原始特征的完整推理管道，并重新加载核验。
        inference = SklearnPipeline([('preprocess', preprocessor), ('model', model)])
        model_path = MODELS / f'{model_id}.joblib'
        joblib.dump(inference, model_path, compress=3)
        loaded = joblib.load(model_path)
        np.testing.assert_allclose(loaded.predict_proba(test_x_raw)[:, 1], probability, atol=1e-10)
        model.get_booster().save_model(MODELS / f'{model_id}.json')
        write_csv(pd.DataFrame(classification_report(test_y, prediction, output_dict=True,
            zero_division=0)).T.reset_index(names='label'), TABLES / f'{model_id}_classification_report.csv')

        # 混淆矩阵与特征重要性图都保存在新文件夹内部。
        plt.figure(figsize=(5.5, 4.6))
        sns.heatmap(confusion_matrix(test_y, prediction, labels=[0, 1]), annot=True, fmt='d',
            cmap='Blues', cbar=False, xticklabels=['未离职 0', '已离职 1'],
            yticklabels=['未离职 0', '已离职 1'])
        plt.xlabel('预测类别'); plt.ylabel('真实类别')
        plt.title(f'{model_id}\n召回率 {result["recall"]:.1%} / 精确率 {result["precision"]:.1%}')
        plt.savefig(PLOTS / f'{model_id}_confusion_matrix.png', bbox_inches='tight', dpi=150); plt.close()
        importance = pd.DataFrame({'feature': fit_x.columns, 'importance': model.feature_importances_})
        importance = importance.sort_values('importance', ascending=False)
        write_csv(importance, TABLES / f'{model_id}_feature_importance.csv')
        top = importance.head(15).iloc[::-1]
        plt.figure(figsize=(8, 6)); plt.barh(top.feature, top.importance, color='#4776a8')
        plt.title(f'{model_id}：XGBoost 特征重要性'); plt.xlabel('gain 重要性')
        plt.savefig(PLOTS / f'{model_id}_feature_importance.png', bbox_inches='tight', dpi=150); plt.close()
        print(f'{model_id}: CV AP={result["cv_average_precision"]:.4f}, '
              f'测试 AP={result["average_precision"]:.4f}', flush=True)

    xgb_results = pd.DataFrame(model_rows).sort_values('cv_average_precision', ascending=False)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    write_csv(xgb_results, TABLES / 'xgboost_results.csv')
    write_csv(predictions, TABLES / 'xgboost_predictions.csv')
    write_json(searches, REPORTS / 'search_config.json')

    # baseline_results.csv 是运行前复制进来的冻结快照；这里只读取本地副本作公平比较。
    comparison = pd.concat([baseline, xgb_results], ignore_index=True, sort=False)
    comparison = comparison.sort_values(['cv_average_precision', 'model_id'], ascending=[False, True])
    write_csv(comparison, TABLES / 'all_model_comparison.csv')
    main_model = xgb_results.iloc[0]
    best_baseline = baseline.sort_values('cv_average_precision', ascending=False).iloc[0]

    # 主模型和最佳传统基线必须出现在 ROC/PR 图中。
    baseline_predictions = pd.read_csv(baseline_predictions_path)
    best_base_predictions = baseline_predictions[baseline_predictions.model_id == best_baseline.model_id]
    best_xgb_predictions = predictions[predictions.model_id == main_model.model_id]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for label, part in [(f'XGBoost: {main_model.model_id}', best_xgb_predictions),
                        (f'传统基线: {best_baseline.model_id}', best_base_predictions)]:
        fpr, tpr, _ = roc_curve(part.y_true, part.probability)
        precision, recall, _ = precision_recall_curve(part.y_true, part.probability)
        axes[0].plot(fpr, tpr, label=label); axes[1].plot(recall, precision, label=label)
    axes[0].plot([0, 1], [0, 1], '--', color='gray')
    axes[1].axhline(test_y.mean(), linestyle='--', color='gray')
    axes[0].set(xlabel='FPR', ylabel='TPR / 召回率', title='ROC：XGBoost 与最佳传统基线')
    axes[1].set(xlabel='召回率', ylabel='精确率', title='PR：XGBoost 与最佳传统基线')
    for ax in axes: ax.legend(fontsize=8)
    fig.tight_layout(); plt.savefig(PLOTS / 'xgboost_vs_baseline.png', bbox_inches='tight', dpi=150); plt.close()

    display_columns = ['model_id', 'cv_average_precision', 'accuracy', 'precision', 'recall',
                       'f1', 'roc_auc', 'average_precision']
    report = f'''# XGBoost 新增主模型结果

原有分步骤实现和 Notebook 未修改。本文件夹独立读取自己的 `raw.csv`、`baseline_results.csv` 和 `baseline_predictions.csv`。

XGBoost 是新增主分类模型；逻辑回归、决策树和随机森林是冻结的传统基线。所有模型采用相同的随机种子42、训练/测试员工划分、五折验证和441人测试集。

三个采样方案中，CV AP 最高的 XGBoost 配置是 **{main_model.model_id}**。

| 指标 | XGBoost主模型 | 最佳传统基线 `{best_baseline.model_id}` |
| --- | ---: | ---: |
| 五折CV AP | {main_model.cv_average_precision:.4f} | {best_baseline.cv_average_precision:.4f} |
| 测试准确率 | {main_model.accuracy:.4f} | {best_baseline.accuracy:.4f} |
| 测试精确率 | {main_model.precision:.4f} | {best_baseline.precision:.4f} |
| 测试召回率 | {main_model.recall:.4f} | {best_baseline.recall:.4f} |
| 测试F1 | {main_model.f1:.4f} | {best_baseline.f1:.4f} |
| 测试ROC-AUC | {main_model.roc_auc:.4f} | {best_baseline.roc_auc:.4f} |
| 测试AP | {main_model.average_precision:.4f} | {best_baseline.average_precision:.4f} |

## 三个 XGBoost 配置

{markdown_table(xgb_results[display_columns])}

参数选择只使用训练集五折 AP，测试集不参与选择。若 XGBoost 没有超过某个基线，也保留真实结果，不使用测试数据追调参数。

![XGBoost与最佳基线](../plots/xgboost_vs_baseline.png)
'''
    (REPORTS / '结果说明.md').write_text(report, encoding='utf-8')
    versions = {name: importlib.metadata.version(name) for name in
        ['numpy', 'pandas', 'scikit-learn', 'imbalanced-learn', 'xgboost']}
    write_json({'search_mode': args.search, 'seed': SEED, 'python': platform.python_version(),
        'packages': versions, 'raw_sha256': raw_hash, 'raw_unchanged': raw_hash == hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        'train_rows': len(train), 'test_rows': len(test), 'train_test_overlap': 0,
        'xgboost_models': len(xgb_results), 'cv_fits': sum(item['fit_count'] for item in searches),
        'main_model': main_model.model_id, 'best_baseline': best_baseline.model_id,
        'prediction_metric_checks': 'passed', 'saved_model_reload': 'passed'}, REPORTS / 'run_summary.json')
    print(f'完成：XGBoost 主模型为 {main_model.model_id}，结果见 outputs/reports/结果说明.md。')


if __name__ == '__main__':
    main()
